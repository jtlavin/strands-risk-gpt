#!/usr/bin/env python3
"""
Simple script to check AWS Bedrock connectivity
Tests credentials, region access, and model availability
"""

import os
import sys
import boto3
from botocore.exceptions import ClientError, NoCredentialsError, PartialCredentialsError
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

def print_step(step_num, message):
    """Print a formatted step message"""
    print(f"\n{'='*60}")
    print(f"STEP {step_num}: {message}")
    print(f"{'='*60}")

def print_success(message):
    """Print success message"""
    print(f"✅ SUCCESS: {message}")

def print_error(message):
    """Print error message"""
    print(f"❌ ERROR: {message}")

def print_info(message):
    """Print info message"""
    print(f"ℹ️  INFO: {message}")

def check_aws_credentials():
    """Check if AWS credentials are configured"""
    print_step(1, "Checking AWS Credentials")

    # Check environment variables
    access_key = os.getenv("AWS_ACCESS_KEY_ID")
    secret_key = os.getenv("AWS_SECRET_ACCESS_KEY")
    session_token = os.getenv("AWS_SESSION_TOKEN")
    region = os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION")

    print_info(f"AWS_REGION: {region or 'NOT SET'}")
    print_info(f"AWS_ACCESS_KEY_ID: {'SET' if access_key else 'NOT SET'}")
    print_info(f"AWS_SECRET_ACCESS_KEY: {'SET' if secret_key else 'NOT SET'}")
    print_info(f"AWS_SESSION_TOKEN: {'SET' if session_token else 'NOT SET'}")

    if not region:
        print_error("AWS_REGION is not set!")
        print_info("Set it in your .env file: AWS_REGION=eu-central-1")
        return None

    if not access_key and not secret_key:
        print_info("Credentials not in environment, checking AWS CLI config...")

    return region

def test_bedrock_runtime_connection(region):
    """Test connection to Bedrock Runtime service"""
    print_step(2, "Testing Bedrock Runtime Connection")

    try:
        print_info(f"Creating Bedrock Runtime client in region: {region}")
        client = boto3.client('bedrock-runtime', region_name=region)
        print_success("Bedrock Runtime client created successfully")
        return client
    except NoCredentialsError:
        print_error("No AWS credentials found!")
        print_info("Configure credentials using one of these methods:")
        print_info("  1. Run 'aws configure'")
        print_info("  2. Set AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY in .env")
        print_info("  3. Use IAM role (if running on AWS)")
        return None
    except PartialCredentialsError:
        print_error("Incomplete AWS credentials!")
        print_info("Both ACCESS_KEY_ID and SECRET_ACCESS_KEY are required")
        return None
    except Exception as e:
        print_error(f"Failed to create Bedrock Runtime client: {str(e)}")
        return None

def list_available_models(region):
    """List available foundation models in Bedrock"""
    print_step(3, "Listing Available Models")

    try:
        print_info("Creating Bedrock client to list models...")
        bedrock = boto3.client('bedrock', region_name=region)

        print_info("Fetching foundation models...")
        response = bedrock.list_foundation_models()

        models = response.get('modelSummaries', [])

        if not models:
            print_error("No models found!")
            return []

        print_success(f"Found {len(models)} available models")

        # Filter Claude models
        claude_models = [m for m in models if 'claude' in m['modelId'].lower()]

        if claude_models:
            print(f"\n📋 Available Claude Models in {region}:")
            for model in claude_models:
                model_id = model['modelId']
                model_name = model.get('modelName', 'Unknown')
                print(f"  • {model_id}")
                print(f"    Name: {model_name}")

        return claude_models

    except ClientError as e:
        error_code = e.response['Error']['Code']
        error_msg = e.response['Error']['Message']
        print_error(f"AWS API Error: {error_code}")
        print_error(f"Message: {error_msg}")

        if error_code == 'UnrecognizedClientException':
            print_info("Credentials are invalid or expired")
        elif error_code == 'AccessDeniedException':
            print_info("Your AWS account doesn't have permission to access Bedrock")
            print_info("Required permissions: bedrock:ListFoundationModels")

        return []
    except Exception as e:
        print_error(f"Unexpected error: {str(e)}")
        return []

def test_model_invocation(runtime_client, model_id):
    """Test invoking a specific model"""
    print_step(4, f"Testing Model Invocation: {model_id}")

    try:
        print_info("Preparing test request...")

        # Simple test prompt
        request_body = {
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": 100,
            "messages": [
                {
                    "role": "user",
                    "content": "Say 'Hello, Bedrock is working!' and nothing else."
                }
            ]
        }

        import json
        print_info(f"Invoking model: {model_id}")

        response = runtime_client.invoke_model(
            modelId=model_id,
            body=json.dumps(request_body)
        )

        # Parse response
        response_body = json.loads(response['body'].read())

        if 'content' in response_body and len(response_body['content']) > 0:
            message = response_body['content'][0].get('text', '')
            print_success("Model invocation successful!")
            print(f"\n📨 Model Response:")
            print(f"  {message}")
            return True
        else:
            print_error("Model returned unexpected response format")
            print(f"Response: {response_body}")
            return False

    except ClientError as e:
        error_code = e.response['Error']['Code']
        error_msg = e.response['Error']['Message']
        print_error(f"AWS API Error: {error_code}")
        print_error(f"Message: {error_msg}")

        if error_code == 'AccessDeniedException':
            print_info("Your AWS account doesn't have permission to invoke this model")
            print_info(f"Required permissions: bedrock:InvokeModel for {model_id}")
            print_info("You may need to request model access in AWS Bedrock console")
        elif error_code == 'ResourceNotFoundException':
            print_info(f"Model {model_id} not found in {runtime_client.meta.region_name}")
            print_info("Try a different model ID or region")
        elif error_code == 'ValidationException':
            print_info("Request validation failed - check model ID format")

        return False
    except Exception as e:
        print_error(f"Unexpected error: {str(e)}")
        import traceback
        print(traceback.format_exc())
        return False

def main():
    """Main function"""
    print("\n" + "="*60)
    print("AWS BEDROCK CONNECTION CHECKER")
    print("="*60)

    # Step 1: Check credentials
    region = check_aws_credentials()
    if not region:
        print("\n" + "="*60)
        print("❌ FAILED: AWS region not configured")
        print("="*60)
        sys.exit(1)

    # Step 2: Test Bedrock Runtime connection
    runtime_client = test_bedrock_runtime_connection(region)
    if not runtime_client:
        print("\n" + "="*60)
        print("❌ FAILED: Could not create Bedrock Runtime client")
        print("="*60)
        sys.exit(1)

    # Step 3: List available models
    claude_models = list_available_models(region)

    # Step 4: Test model invocation with a known model
    # Try the model from config.py
    test_model_ids = [
        "anthropic.claude-sonnet-4-5-20250929-v1:0",  # From config.py
        "anthropic.claude-3-haiku-20240307-v1:0",     # Common fallback
        "anthropic.claude-3-5-sonnet-20241022-v2:0",  # Alternative
    ]

    # If we found Claude models, use the first one
    if claude_models:
        test_model_ids.insert(0, claude_models[0]['modelId'])

    success = False
    for model_id in test_model_ids:
        if test_model_invocation(runtime_client, model_id):
            success = True
            break
        print_info(f"Trying next model...")

    # Final summary
    print("\n" + "="*60)
    if success:
        print("✅ ALL CHECKS PASSED")
        print("="*60)
        print_success("AWS Bedrock is properly configured and working!")
        print_info(f"Region: {region}")
        print_info(f"Runtime client: OK")
        print_info(f"Model invocation: OK")
        sys.exit(0)
    else:
        print("⚠️  PARTIAL SUCCESS")
        print("="*60)
        print_info("Could connect to Bedrock but model invocation failed")
        print_info("Check that you have requested access to Claude models in AWS Console")
        print_info("Go to: AWS Console → Bedrock → Model access → Request access")
        sys.exit(1)

if __name__ == "__main__":
    main()
