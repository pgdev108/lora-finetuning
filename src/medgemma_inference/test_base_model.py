#!/usr/bin/env python3
"""
Simple script to test the base MedGemma model (non-merged) locally.

Usage:
    python test_base_model.py
    python test_base_model.py --symptoms "Patient reports redness" --image-url "https://example.com/image.jpg"
"""

import argparse
import json
import sys
from pathlib import Path

# Add current directory to path
code_dir = Path(__file__).parent
sys.path.insert(0, str(code_dir))

from inference import model_fn, input_fn, predict_fn, output_fn


def test_base_model(symptoms=None, image_url=None, image_base64=None, max_new_tokens=256):
    """
    Test the base MedGemma model (non-merged) with a simple example.
    """
    print("=" * 80)
    print("🧪 Testing Base MedGemma Model (Non-Merged)")
    print("=" * 80)
    print()
    
    # Step 1: Load base model
    print("📦 Step 1: Loading base model...")
    print("-" * 80)
    try:
        model_dict = model_fn(model_dir=None, use_lora_model=False)
        print(f"✅ Model loaded successfully!")
        print(f"   Model type: {model_dict.get('model_type', 'unknown')}")
        print(f"   Device: {model_dict['device']}")
        print(f"   Dtype: {model_dict.get('dtype', 'unknown')}")
        print()
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        import traceback
        traceback.print_exc()
        return None
    
    # Step 2: Prepare input
    print("📝 Step 2: Preparing input...")
    print("-" * 80)
    
    # Use provided values or defaults
    if not symptoms:
        symptoms = (
            "Patient: I'm a 32-year-old with an itchy red patch on my forearm for about 7 days.\n"
            "Patient: It started small after gardening and has slowly grown to ~3 cm across.\n"
            "Patient: It burns slightly after I shower and gets worse with heat.\n"
            "Patient: No fever. I do have seasonal allergies. No new soaps or lotions.\n"
            "Patient: I tried OTC hydrocortisone cream for 2 days with mild relief.\n"
            "Patient: No known drug allergies."
        )
    
    if not image_url and not image_base64:
        # Use default test image URL
        image_url = "https://mdmedicalclinics.com/wp-content/uploads/2025/09/image-2025-09-05T021140.308.jpg"
        print("   Using default test image URL")
    
    payload = {
        "symptoms": symptoms,
        "max_new_tokens": max_new_tokens,
        "temperature": 0.6,
        "top_p": 0.9,
    }
    
    if image_url:
        payload["image_url"] = image_url
    elif image_base64:
        payload["image_base64"] = image_base64
    
    print(f"   Symptoms: {symptoms[:100]}...")
    if image_url:
        print(f"   Image URL: {image_url}")
    print()
    
    # Step 3: Parse input
    print("🔄 Step 3: Parsing input...")
    print("-" * 80)
    try:
        request_body = json.dumps(payload)
        input_data = input_fn(request_body, "application/json")
        print("✅ Input parsed successfully")
        print()
    except Exception as e:
        print(f"❌ Error parsing input: {e}")
        import traceback
        traceback.print_exc()
        return None
    
    # Step 4: Run inference
    print("🚀 Step 4: Running inference...")
    print("-" * 80)
    print("   (This may take 30-60 seconds depending on token count)")
    print()
    try:
        prediction = predict_fn(input_data, model_dict)
        print("✅ Inference completed successfully")
        print()
    except Exception as e:
        print(f"❌ Error during inference: {e}")
        import traceback
        traceback.print_exc()
        return None
    
    # Step 5: Format output
    print("📤 Step 5: Formatting output...")
    print("-" * 80)
    try:
        response_body = output_fn(prediction, "application/json")
        print("✅ Output formatted successfully")
        print()
    except Exception as e:
        print(f"❌ Error formatting output: {e}")
        import traceback
        traceback.print_exc()
        return None
    
    # Display results
    print("=" * 80)
    print("📊 RESULTS")
    print("=" * 80)
    print()
    print("Generated Summary:")
    print("-" * 80)
    print(prediction.get("summary", "No summary generated"))
    print("-" * 80)
    print()
    print("Full Response (JSON):")
    print(json.dumps(prediction, indent=2))
    print("=" * 80)
    
    return prediction


def main():
    parser = argparse.ArgumentParser(
        description="Test base MedGemma model (non-merged) locally",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Test with default values
  python test_base_model.py
  
  # Test with custom symptoms and image
  python test_base_model.py \\
    --symptoms "Patient reports severe itching and redness" \\
    --image-url "https://example.com/skin-image.jpg" \\
    --max-new-tokens 1024
  
  # Test with JSON file
  python test_base_model.py --json test_payload.json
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
    
    args = parser.parse_args()
    
    # Load from JSON file if provided
    if args.json:
        json_path = Path(args.json)
        if not json_path.exists():
            print(f"❌ Error: JSON file not found: {args.json}")
            return 1
        
        with open(json_path, "r") as f:
            payload = json.load(f)
        
        # Handle image_path as alias for image_url
        if "image_path" in payload and "image_url" not in payload:
            payload["image_url"] = payload.pop("image_path")
        
        result = test_base_model(
            symptoms=payload.get("symptoms"),
            image_url=payload.get("image_url"),
            image_base64=payload.get("image_base64"),
            max_new_tokens=payload.get("max_new_tokens", 256)
        )
    else:
        result = test_base_model(
            symptoms=args.symptoms,
            image_url=args.image_url,
            image_base64=args.image_base64,
            max_new_tokens=args.max_new_tokens
        )
    
    if result:
        print("\n✅ Test completed successfully!")
        return 0
    else:
        print("\n❌ Test failed")
        return 1


if __name__ == "__main__":
    exit(main())


