import boto3
from dotenv import load_dotenv
import os

load_dotenv()

s3_client = boto3.client(
    's3',
    aws_access_key_id=os.getenv('AWS_ACCESS_KEY_ID'),
    aws_secret_access_key=os.getenv('AWS_SECRET_ACCESS_KEY'),
    region_name=os.getenv('AWS_REGION')
)

# Test connection
try:
    # Test listing bucket contents
    response = s3_client.list_objects_v2(Bucket='ragpdfagent1')
    print("✅ Successfully connected to ragpdfagent1!")
    
    # Test putting a simple object
    s3_client.put_object(
        Bucket='ragpdfagent1',
        Key='test-file.txt',
        Body=b'Hello from RAG app!'
    )
    print("✅ Successfully uploaded test file!")
    
except Exception as e:
    print(f"❌ Connection failed: {e}")
