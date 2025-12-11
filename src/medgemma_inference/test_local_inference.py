#!/usr/bin/env python3
"""
Local testing script for SageMaker inference code
Tests the inference.py functions locally before deploying to SageMaker endpoint

Usage:
    python test_local_inference.py --json test_payload.json
    python test_local_inference.py --symptoms "Patient reports redness" --image-url "https://example.com/image.jpg"
"""

import argparse
import json
import sys
import os
from pathlib import Path

# Add current directory to path to import inference module
code_dir = Path(__file__).parent
sys.path.insert(0, str(code_dir))

# Import inference functions
try:
    from inference import model_fn, input_fn, predict_fn, output_fn
except ImportError as e:
    print(f"Error importing inference module: {e}")
    print(f"Make sure you're running from the project root directory")
    import traceback
    traceback.print_exc()
    sys.exit(1)


def test_inference(payload, model_dir=None, use_lora_model=True):
    """
    Test the full inference pipeline locally
    
    Args:
        payload: Dictionary with symptoms, image_url/image_base64, and optional parameters
        model_dir: Path to model directory (default: None, uses default based on use_lora_model)
        use_lora_model: If True, uses merged model (base + LoRA adapter)
                       If False, uses base model only (default: True)
    """
    print("=" * 80)
    print("Local Inference Test")
    print("=" * 80)
    if model_dir:
        print(f"Model directory: {model_dir}")
    else:
        model_type = "merged (base + LoRA adapter)" if use_lora_model else "base model only"
        print(f"Model: {model_type}")
    print(f"Use LoRA model: {use_lora_model}")
    print(f"Payload: {json.dumps({k: v[:100] + '...' if isinstance(v, str) and len(v) > 100 else v for k, v in payload.items()}, indent=2)}")
    print()
    
    # Step 1: Load model (this is called once when endpoint starts)
    print("Step 1: Loading model...")
    print("-" * 80)
    try:
        model_dict = model_fn(model_dir, use_lora_model=use_lora_model)
        print("✓ Model loaded successfully")
        print(f"  Device: {model_dict['device']}")
        print(f"  Dtype: {model_dict.get('dtype', 'unknown')}")
        print(f"  Model type: {model_dict.get('model_type', 'unknown')}")
        print()
    except Exception as e:
        print(f"✗ Error loading model: {e}")
        import traceback
        traceback.print_exc()
        return None
    
    # Step 2: Parse input (simulate API Gateway request)
    print("Step 2: Parsing input...")
    print("-" * 80)
    try:
        request_body = json.dumps(payload)
        input_data = input_fn(request_body, "application/json")
        print("✓ Input parsed successfully")
        print(f"  Symptoms: {input_data.get('symptoms', '')[:100]}...")
        print(f"  Max tokens: {input_data.get('max_new_tokens', 768)}")
        print()
    except Exception as e:
        print(f"✗ Error parsing input: {e}")
        import traceback
        traceback.print_exc()
        return None
    
    # Step 3: Run prediction
    print("Step 3: Running inference...")
    print("-" * 80)
    print("(This may take 30-60 seconds depending on token count)")
    print()
    try:
        prediction = predict_fn(input_data, model_dict)
        print("✓ Inference completed successfully")
        print()
    except Exception as e:
        print(f"✗ Error during inference: {e}")
        import traceback
        traceback.print_exc()
        return None
    
    # Step 4: Format output
    print("Step 4: Formatting output...")
    print("-" * 80)
    try:
        response_body = output_fn(prediction, "application/json")
        print("✓ Output formatted successfully")
        print()
    except Exception as e:
        print(f"✗ Error formatting output: {e}")
        import traceback
        traceback.print_exc()
        return None
    
    # Display results
    print("=" * 80)
    print("RESULTS")
    print("=" * 80)
    print(json.dumps(prediction, indent=2))
    print("=" * 80)
    
    return prediction


def main():
    parser = argparse.ArgumentParser(
        description="Test SageMaker inference code locally",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Using JSON file with merged model (default)
  python test_local_inference.py --json test_payload.json
  
  # Using JSON file with base model only
  python test_local_inference.py --json test_payload.json --no-use-lora-model
  
  # Using command line arguments with merged model
  python test_local_inference.py \\
    --symptoms "Patient reports redness and itching" \\
    --image-url "https://example.com/image.jpg" \\
    --max-new-tokens 256
  
  # Using command line arguments with base model only
  python test_local_inference.py \\
    --symptoms "Patient reports redness and itching" \\
    --image-url "https://example.com/image.jpg" \\
    --max-new-tokens 256 \\
    --no-use-lora-model
        """
    )
    
    parser.add_argument(
        "--json",
        help="Path to JSON file containing the payload"
    )
    parser.add_argument(
        "--symptoms",
        help="Patient symptoms description"
    )
    parser.add_argument(
        "--image-url",
        help="URL of the medical image"
    )
    parser.add_argument(
        "--image-base64",
        help="Base64-encoded image (alternative to image-url)"
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=256,
        help="Maximum number of tokens to generate (default: 256)"
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.6,
        help="Temperature for sampling (default: 0.6)"
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=0.9,
        help="Top-p for sampling (default: 0.9)"
    )
    parser.add_argument(
        "--model-dir",
        help="Path to model directory (default: uses default based on --use-lora-model flag)"
    )
    parser.add_argument(
        "--use-lora-model",
        action="store_true",
        help="Use merged model (base + LoRA adapter). This is the default behavior."
    )
    parser.add_argument(
        "--no-use-lora-model",
        dest="use_lora_model",
        action="store_false",
        help="Use base model only (disable LoRA adapter). Overrides --use-lora-model."
    )
    
    # Set default value after adding arguments
    parser.set_defaults(use_lora_model=True)
    
    args = parser.parse_args()
    
    # Load payload from JSON file or build from arguments
    if args.json:
        json_path = Path(args.json)
        if not json_path.exists():
            print(f"Error: JSON file not found: {args.json}")
            return 1
        
        with open(json_path, "r") as f:
            payload = json.load(f)
        
        # Handle image_path as alias for image_url
        if "image_path" in payload and "image_url" not in payload:
            payload["image_url"] = payload.pop("image_path")
    else:
        # Build payload from command line arguments
        if not args.symptoms:
            parser.error("--symptoms is required when not using --json")
        
        if not args.image_url and not args.image_base64:
            parser.error("Either --image-url or --image-base64 is required when not using --json")
        
        payload = {
            "symptoms": args.symptoms,
            "max_new_tokens": args.max_new_tokens,
            "temperature": args.temperature,
            "top_p": args.top_p,
        }
        
        if args.image_url:
            payload["image_url"] = args.image_url
        elif args.image_base64:
            payload["image_base64"] = args.image_base64
    
    # Run test
    result = test_inference(payload, args.model_dir, use_lora_model=args.use_lora_model)
    
    if result:
        print("\n✓ All tests passed!")
        return 0
    else:
        print("\n✗ Tests failed")
        return 1


if __name__ == "__main__":
    exit(main())

