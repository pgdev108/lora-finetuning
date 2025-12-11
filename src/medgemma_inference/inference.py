"""
SageMaker inference script for MedGemma model
This script will be executed by SageMaker when the endpoint is invoked.
"""

import sys
import os
import json

# Disable PyTorch Dynamo/compile at environment level for inference-only workloads
os.environ["TORCH_COMPILE_DISABLE"] = "1"

# Import torch first (must happen before importing transformers)
try:
    import torch
    # Disable torch.compile() / Dynamo to avoid compilation errors with gemma3 model
    try:
        import torch._dynamo
        torch._dynamo.config.suppress_errors = True
    except Exception:
        pass
except ImportError as e:
    print(f"ERROR: Failed to import torch: {e}")
    raise

from PIL import Image
import io
import base64
import re

# Import transformers - with PyTorch 2.2.0+ and transformers >=4.50.0,
# we can use AutoModelForImageTextToText which properly loads Gemma3ForConditionalGeneration
try:
    from transformers import AutoProcessor, AutoModelForImageTextToText
except ImportError as e:
    print(f"ERROR: Failed to import transformers classes: {e}")
    raise
except Exception as e:
    print(f"ERROR: Unexpected error importing transformers: {e}")
    import traceback
    traceback.print_exc()
    raise

import requests


def model_fn(model_dir=None, use_lora_model=True):
    """
    Load the model and processor.
    SageMaker will call this function once when the endpoint starts.
    For local use, can be called with model_dir=None to use default model path.
    
    Args:
        model_dir: Path to the model directory (contents of model.tar.gz)
                   If None, uses default model path based on use_lora_model
        use_lora_model: If True, uses merged model (base + LoRA adapter)
                       If False, uses base model only (default: True)
    
    Returns:
        Dictionary containing model, processor, and device
    """
    # If model_dir not provided, determine based on use_lora_model flag
    if model_dir is None:
        if use_lora_model:
            # Use merged model (base + LoRA adapter)
            code_dir = os.path.dirname(os.path.abspath(__file__))
            model_dir = os.path.join(code_dir, "..", "medgemma_tuning", "medgemma-4b-it-scim-merged")
            model_dir = os.path.normpath(model_dir)
            print(f"Using merged model (base + LoRA adapter): {model_dir}")
        else:
            # Use base model only
            model_dir = "google/medgemma-4b-it"
            print(f"Using base model only: {model_dir}")
    
    # Determine device and dtype
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        prefer_bf16 = torch.cuda.is_bf16_supported()
        dtype = torch.bfloat16 if prefer_bf16 else torch.float16
    else:
        dtype = torch.float32
    
    try:
        # Load processor
        processor = AutoProcessor.from_pretrained(
            model_dir, 
            trust_remote_code=True
        )
        
        # Load model - AutoModelForImageTextToText supports gemma3 model type
        model = AutoModelForImageTextToText.from_pretrained(
            model_dir,
            torch_dtype=dtype,
            device_map="auto" if device.type == "cuda" else None,
            trust_remote_code=True,
        )
        if device.type != "cuda":
            model.to(device)
        model.eval()
        
        return {
            "model": model,
            "processor": processor,
            "device": device,
            "dtype": dtype,
            "model_type": "merged" if use_lora_model else "base"
        }
    except Exception as e:
        print(f"ERROR: Failed to load model: {e}")
        import traceback
        traceback.print_exc()
        raise


def input_fn(request_body, request_content_type):
    """
    Parse input data from the request.
    
    Args:
        request_body: The body of the request
        request_content_type: The content type of the request
    
    Returns:
        Parsed input data as dictionary
    """
    if request_content_type == 'application/json':
        data = json.loads(request_body)
        return data
    else:
        raise ValueError(f"Unsupported content type: {request_content_type}")


def load_prompts(prompts_dir, max_new_tokens=768):
    """
    Load system and user prompts from files.
    
    Args:
        prompts_dir: Directory containing prompt files
        max_new_tokens: Maximum tokens for generation (determines which prompt template to use)
    
    Returns:
        Tuple of (system_prompt, user_prompt_template)
    """
    # Use concise prompt for shorter token limits (<= 256 tokens)
    # Use detailed prompt for longer token limits (> 256 tokens)
    if max_new_tokens <= 256:
        system_prompt_path = os.path.join(prompts_dir, "system_prompt_concise.txt")
    else:
        system_prompt_path = os.path.join(prompts_dir, "system_prompt.txt")
    
    user_prompt_path = os.path.join(prompts_dir, "user_prompt_template.txt")
    
    # Load system prompt (with fallback)
    if os.path.exists(system_prompt_path):
        with open(system_prompt_path, "r", encoding="utf-8") as f:
            system_prompt = f.read().strip()
    else:
        # Fallback to default if specific prompt file doesn't exist
        fallback_path = os.path.join(prompts_dir, "system_prompt.txt")
        if os.path.exists(fallback_path):
            with open(fallback_path, "r", encoding="utf-8") as f:
                system_prompt = f.read().strip()
        else:
            system_prompt = "You are a helpful clinical assistant. You analyze medical images and patient symptoms to provide comprehensive summaries."
    
    # Load user prompt template
    if os.path.exists(user_prompt_path):
        with open(user_prompt_path, "r", encoding="utf-8") as f:
            user_prompt_template = f.read().strip()
    else:
        user_prompt_template = "Patient Symptoms:\n{patient_symptoms}"
    
    return system_prompt, user_prompt_template


def _clean_output(text: str) -> str:
    """Clean and deduplicate model output."""
    # Remove Chinese dots
    text = re.sub(r'点+', '', text)
    
    # Remove duplicate summary - find first occurrence of "Technical Summary" and cut if repeated
    marker = "*1. Technical Summary"
    first_idx = text.find(marker)
    if first_idx != -1:
        second_idx = text.find(marker, first_idx + len(marker))
        if second_idx != -1:
            text = text[:second_idx].strip()
    
    # Stop at "*Important:*" section if it appears (this is the intended end point)
    important_marker = "*Important:*"
    important_idx = text.find(important_marker)
    if important_idx != -1:
        # Find the end of the Important section (next line or end of text)
        # Look for the end of the sentence after "*Important:*"
        end_markers = [
            "please see a doctor.",
            "please see a doctor",
            "see a doctor.",
            "see a doctor",
        ]
        for end_marker in end_markers:
            end_idx = text.find(end_marker, important_idx)
            if end_idx != -1:
                # Include the end marker and stop there
                text = text[:end_idx + len(end_marker)].strip()
                break
        else:
            # If no end marker found, take up to 200 chars after Important marker
            text = text[:important_idx + len(important_marker) + 200].strip()
    
    # Remove "Display the following disclaimer:" patterns and everything after
    display_disclaimer_pattern = r'Display\s+(?:the\s+following\s+)?disclaimer:?\s*'
    display_idx = text.find("Display")
    if display_idx != -1 and "disclaimer" in text[display_idx:display_idx+50].lower():
        text = text[:display_idx].strip()
    
    # Remove "Display More" and similar continuation markers
    continuation_markers = [
        r'Display\s+More',
        r'Continue\s+reading',
        r'See\s+more',
        r'\.\.\.',
    ]
    for marker in continuation_markers:
        match = re.search(marker, text, re.IGNORECASE)
        if match:
            text = text[:match.start()].strip()
            break
    
    # Remove duplicate disclaimers - more aggressive pattern matching
    # Pattern 1: Standard disclaimer format
    disclaimer_patterns = [
        r'Disclaimer:\s*[^\n]*(?:This\s+information[^\n]*(?:\n[^\n]*)*?healthcare\s+professional[^\n]*)',
        r'\*Disclaimer:\*[^*]+',
        r'Disclaimer[^\n]*(?:\n[^\n]*)*?healthcare\s+professional[^\n]*',
    ]
    
    for pattern in disclaimer_patterns:
        matches = list(re.finditer(pattern, text, re.DOTALL | re.IGNORECASE))
        if len(matches) > 1:
            # Keep only the first occurrence, remove all others
            first_end = matches[0].end()
            # Remove all subsequent matches
            for match in reversed(matches[1:]):
                text = text[:match.start()] + text[match.end():]
            break
    
    # Remove any remaining "Display the following disclaimer:" text
    text = re.sub(r'Display\s+(?:the\s+following\s+)?disclaimer:?\s*', '', text, flags=re.IGNORECASE)
    
    # Clean trailing characters
    text = text.rstrip(' \t\n\r点。.')
    return text.strip()


def predict_fn(input_data, model_dict):
    """
    Run inference on the input data.
    
    Args:
        input_data: Parsed input data from input_fn
        model_dict: Dictionary from model_fn containing model, processor, device
    
    Returns:
        Dictionary with inference results
    """
    try:
        model = model_dict["model"]
        processor = model_dict["processor"]
        device = model_dict["device"]
        
        # Extract parameters
        symptoms = input_data.get("symptoms", "")
        max_new_tokens = input_data.get("max_new_tokens", 768)
        temperature = input_data.get("temperature", 0.6)
        top_p = input_data.get("top_p", 0.9)
        
        # Load image
        if "image_base64" in input_data:
            image_data = base64.b64decode(input_data["image_base64"])
            image = Image.open(io.BytesIO(image_data)).convert("RGB")
        elif "image_url" in input_data:
            response = requests.get(input_data["image_url"], timeout=30)
            response.raise_for_status()
            image = Image.open(io.BytesIO(response.content)).convert("RGB")
        else:
            raise ValueError("Either 'image_base64' or 'image_url' must be provided")
        
        # Determine which model type we're using
        model_type = model_dict.get("model_type", "base")
        use_lora_model = (model_type == "merged")
        
        # Load prompts (select template based on max_new_tokens and model type)
        code_dir = os.path.dirname(os.path.abspath(__file__))
        prompts_dir = os.path.join(code_dir, "prompts")
        
        # Ensure prompts directory exists
        if not os.path.exists(prompts_dir):
            # Try alternative path (if running from different location)
            prompts_dir = os.path.join(os.path.dirname(code_dir), "medgemma_inference", "prompts")
        
        # IMPORTANT: Use different prompts based on model type
        # The merged model was fine-tuned on a simple prompt format:
        # "Given this dermatology image, what is the most likely skin condition? Answer only with the condition name."
        # So we need to use a similar format for the merged model to get good results
        if use_lora_model:
            # Use the training-style prompt for merged (fine-tuned) model
            print("Using training-style prompt for fine-tuned model (matches training format)")
            # Match the training prompt format but allow for more detailed response
            if symptoms and symptoms.strip():
                # Incorporate symptoms but keep prompt similar to training
                user_prompt_text = (
                    f"Given this dermatology image and patient symptoms: {symptoms}\n\n"
                    "What is the most likely skin condition? Provide the condition name and a brief explanation."
                )
            else:
                # Match exact training format
                user_prompt_text = (
                    "Given this dermatology image, what is the most likely skin condition? "
                    "Answer only with the condition name."
                )
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image},
                        {"type": "text", "text": user_prompt_text},
                    ],
                },
            ]
        else:
            # Use comprehensive prompts for base model
            if os.path.exists(prompts_dir):
                # Pass max_new_tokens to select appropriate prompt template
                system_prompt, user_prompt_template = load_prompts(prompts_dir, max_new_tokens)
            else:
                # Fallback to default prompts
                print(f"Warning: Prompts directory not found at {prompts_dir}, using defaults")
                system_prompt = "You are a helpful clinical assistant. You analyze medical images and patient symptoms to provide comprehensive summaries."
                user_prompt_template = "Patient Symptoms:\n{patient_symptoms}"
            
            # Build messages for base model
            user_prompt = user_prompt_template.format(patient_symptoms=symptoms)
            messages = [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_prompt},
                        {"type": "image", "image": image},
                    ],
                },
            ]
        
        # Apply chat template and process inputs
        # For merged model (no system prompt), use add_generation_prompt=True
        # For base model (with system prompt), also use add_generation_prompt=True
        prompt_text = processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=False,
            continue_final_message=False,
        )
        
        # Extract images from messages for processing
        # The image is already in the messages, so we need to pass it separately
        image_list = [image]  # Single image for this inference
        
        proc_inputs = processor(
            text=prompt_text, images=image_list, return_tensors="pt"
        )
        
        # Move to device
        for k, v in proc_inputs.items():
            if hasattr(v, "to"):
                proc_inputs[k] = v.to(device)
        
        # Generate
        # Note: We rely on _clean_output() to remove unwanted disclaimers and stop sequences
        # The improved cleaning function will handle "Display the following disclaimer:" patterns
        use_sampling = device.type != "mps"  # MPS doesn't support sampling well
        with torch.no_grad():
            try:
                outputs = model.generate(
                    **proc_inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=use_sampling,
                    temperature=temperature if use_sampling else None,
                    top_p=top_p if use_sampling else None,
                    eos_token_id=processor.tokenizer.eos_token_id,
                )
            except RuntimeError as e:
                if "probability tensor" in str(e) or "inf" in str(e) or "nan" in str(e):
                    # Fallback to greedy decoding
                    outputs = model.generate(
                        **proc_inputs,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                        eos_token_id=processor.tokenizer.eos_token_id,
                    )
                else:
                    raise
        
        # Decode and clean output
        input_len = proc_inputs["input_ids"].shape[-1]
        text = processor.batch_decode(
            outputs[:, input_len:], skip_special_tokens=True
        )[0]
        cleaned_text = _clean_output(text)
        
        return {"summary": cleaned_text}
    except Exception as e:
        print(f"ERROR in predict_fn: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        raise


def output_fn(prediction, response_content_type):
    """
    Format the prediction for the response.
    
    Args:
        prediction: Output from predict_fn
        response_content_type: The desired response content type
    
    Returns:
        Formatted response body
    """
    if response_content_type == 'application/json':
        return json.dumps(prediction)
    else:
        raise ValueError(f"Unsupported content type: {response_content_type}")

