# """
# MongoDB Utility Script - Clear Users Collection
# This script clears the users collection and optionally recreates indexes with proper sparse configuration.

# Usage:
#     python mongo.py
    
# Or with custom MongoDB URI:
#     python mongo.py --uri "mongodb://user:pass@host:port/db?authSource=admin"
# """

# import os
# import sys
# import asyncio
# from motor.motor_asyncio import AsyncIOMotorClient
# from dotenv import load_dotenv
# import argparse
# from datetime import datetime

# # Load environment variables
# load_dotenv()

# async def clear_users_collection(mongo_uri: str = None, drop_indexes: bool = True):
#     """
#     Clear the users collection in firebase-roles database
    
#     Args:
#         mongo_uri: MongoDB connection string (optional, uses env var if not provided)
#         drop_indexes: If True, drops all indexes before clearing (recommended)
#     """
#     # Get MongoDB URI from parameter or environment
#     if not mongo_uri:
#         mongo_uri = os.getenv("MONGODB_URI")
#         if not mongo_uri:
#             # Construct from individual env vars
#             db_username = os.getenv("DB_USERNAME", "admin")
#             db_password = os.getenv("DB_PASSWORD", "")
#             db_host = os.getenv("DB_HOST", "localhost")
#             db_port = os.getenv("DB_PORT", "27017")
#             mongo_authdb = os.getenv("MONGO_AUTHDB", "admin")
            
#             if db_password:
#                 import urllib.parse
#                 _u = urllib.parse.quote_plus(db_username)
#                 _p = urllib.parse.quote_plus(db_password)
#                 mongo_uri = f"mongodb://{_u}:{_p}@{db_host}:{db_port}/?authSource={mongo_authdb}"
#             else:
#                 mongo_uri = f"mongodb://{db_host}:{db_port}/"
    
#     if not mongo_uri:
#         print("❌ ERROR: MongoDB URI not found. Please provide MONGODB_URI in .env or as argument")
#         return False
    
#     try:
#         print("=" * 60)
#         print("MongoDB Users Collection Cleanup Script")
#         print("=" * 60)
#         print(f"\nConnecting to MongoDB...")
        
#         # Connect to MongoDB
#         client = AsyncIOMotorClient(mongo_uri)
#         db = client["firebase-roles"]
#         users_collection = db["users"]
        
#         # Check connection
#         await client.admin.command('ping')
#         print("✅ Connected to MongoDB successfully")
        
#         # Get current collection stats
#         count = await users_collection.count_documents({})
#         print(f"\n📊 Current collection stats:")
#         print(f"   - Total documents: {count}")
        
#         if count > 0:
#             # Count by userId status
#             null_count = await users_collection.count_documents({"userId": None})
#             non_null_count = await users_collection.count_documents({"userId": {"$ne": None}})
#             print(f"   - Users with userId: null (whitelisted): {null_count}")
#             print(f"   - Users with userId (authenticated): {non_null_count}")
        
#         # Show current indexes
#         print(f"\n📑 Current indexes:")
#         indexes = await users_collection.list_indexes().to_list(length=None)
#         for idx in indexes:
#             idx_name = idx.get("name", "unknown")
#             idx_key = idx.get("key", {})
#             idx_unique = idx.get("unique", False)
#             idx_sparse = idx.get("sparse", False)
#             print(f"   - {idx_name}: {idx_key}")
#             if idx_unique:
#                 print(f"     Unique: {idx_unique}, Sparse: {idx_sparse}")
        
#         # Ask for confirmation
#         print(f"\n⚠️  WARNING: This will delete ALL users from the collection!")
#         if count > 0:
#             response = input("Are you sure you want to continue? (yes/no): ").strip().lower()
#             if response not in ['yes', 'y']:
#                 print("❌ Operation cancelled")
#                 return False
        
#         # Drop indexes if requested
#         if drop_indexes:
#             print(f"\n🗑️  Dropping existing indexes...")
#             for idx in indexes:
#                 idx_name = idx.get("name", "")
#                 # Don't drop _id_ index (MongoDB default)
#                 if idx_name != "_id_":
#                     try:
#                         await users_collection.drop_index(idx_name)
#                         print(f"   ✓ Dropped index: {idx_name}")
#                     except Exception as e:
#                         print(f"   ⚠ Could not drop {idx_name}: {e}")
#                         # Try alternative method
#                         try:
#                             idx_key = idx.get("key", {})
#                             if idx_key:
#                                 key_list = [(k, v) for k, v in idx_key.items()]
#                                 await users_collection.drop_index(key_list)
#                                 print(f"   ✓ Dropped {idx_name} using key pattern")
#                         except Exception as e2:
#                             print(f"   ❌ Failed to drop {idx_name}: {e2}")
            
#             # Wait a moment for indexes to be fully dropped
#             import asyncio
#             await asyncio.sleep(1)
#             print("   ✓ Indexes dropped, ready to recreate")
        
#         # Clear the collection
#         print(f"\n🗑️  Clearing users collection...")
#         result = await users_collection.delete_many({})
#         print(f"   ✓ Deleted {result.deleted_count} documents")
        
#         # Recreate indexes with proper sparse configuration
#         print(f"\n🔧 Recreating indexes with proper configuration...")
        
#         # Create sparse unique index on userId
#         try:
#             await users_collection.create_index(
#                 "userId",
#                 unique=True,
#                 sparse=True,
#                 name="userId_1"
#             )
#             print("   ✓ Created sparse unique index on userId")
#         except Exception as e:
#             print(f"   ⚠ Error creating userId index: {e}")
        
#         # Create unique index on email
#         try:
#             await users_collection.create_index(
#                 "email",
#                 unique=True,
#                 name="email_1"
#             )
#             print("   ✓ Created unique index on email")
#         except Exception as e:
#             print(f"   ⚠ Error creating email index: {e}")
        
#         # Verify indexes
#         print(f"\n✅ Verifying indexes...")
#         final_indexes = await users_collection.list_indexes().to_list(length=None)
#         for idx in final_indexes:
#             idx_name = idx.get("name", "")
#             idx_key = idx.get("key", {})
#             idx_unique = idx.get("unique", False)
#             idx_sparse = idx.get("sparse", False)
            
#             if "userId" in str(idx_key):
#                 if idx_sparse and idx_unique:
#                     print(f"   ✅ {idx_name}: Sparse unique index (CORRECT)")
#                 else:
#                     print(f"   ⚠️  {idx_name}: Missing sparse or unique (NEEDS FIX)")
#             else:
#                 print(f"   ✓ {idx_name}: {idx_key}")
        
#         print(f"\n" + "=" * 60)
#         print("✅ SUCCESS: Users collection cleared and indexes recreated!")
#         print("=" * 60)
#         print("\n📝 Next steps:")
#         print("   1. Restart your backend server")
#         print("   2. The sparse index will allow multiple users with userId: null")
#         print("   3. Try creating users again - duplicate key error should be fixed!")
#         print()
        
#         return True
        
#     except Exception as e:
#         print(f"\n❌ ERROR: {e}")
#         print("\nTroubleshooting:")
#         print("   1. Check your MongoDB connection string")
#         print("   2. Verify database name is 'firebase-roles'")
#         print("   3. Ensure you have write permissions")
#         return False
    
#     finally:
#         if 'client' in locals():
#             client.close()
#             print("\n🔌 MongoDB connection closed")

# async def fix_userid_index(mongo_uri: str = None, force: bool = False):
#     """
#     Fix the userId index by dropping and recreating it as sparse
#     This should be run while the backend server is STOPPED
    
#     Args:
#         mongo_uri: MongoDB connection string (optional, uses env var if not provided)
#         force: If True, drops index even if it appears correct
#     """
#     # Get MongoDB URI from parameter or environment
#     if not mongo_uri:
#         mongo_uri = os.getenv("MONGODB_URI")
#         if not mongo_uri:
#             # Construct from individual env vars
#             db_username = os.getenv("DB_USERNAME", "admin")
#             db_password = os.getenv("DB_PASSWORD", "")
#             db_host = os.getenv("DB_HOST", "localhost")
#             db_port = os.getenv("DB_PORT", "27017")
#             mongo_authdb = os.getenv("MONGO_AUTHDB", "admin")
            
#             if db_password:
#                 import urllib.parse
#                 _u = urllib.parse.quote_plus(db_username)
#                 _p = urllib.parse.quote_plus(db_password)
#                 mongo_uri = f"mongodb://{_u}:{_p}@{db_host}:{db_port}/?authSource={mongo_authdb}"
#             else:
#                 mongo_uri = f"mongodb://{db_host}:{db_port}/"
    
#     if not mongo_uri:
#         print("❌ ERROR: MongoDB URI not found. Please provide MONGODB_URI in .env or as argument")
#         return False
    
#     try:
#         print("=" * 60)
#         print("Fix userId Index - Make it Sparse")
#         print("=" * 60)
#         print("\n⚠️  IMPORTANT: Backend server should be STOPPED before running this!")
#         print()
        
#         # Connect to MongoDB
#         client = AsyncIOMotorClient(mongo_uri)
#         db = client["firebase-roles"]
#         users_collection = db["users"]
        
#         # Check connection
#         await client.admin.command('ping')
#         print("✅ Connected to MongoDB successfully\n")
        
#         # Get current indexes
#         print("📑 Checking current indexes...")
#         indexes = await users_collection.list_indexes().to_list(length=None)
#         userId_index = None
        
#         for idx in indexes:
#             idx_name = idx.get("name", "")
#             idx_key = idx.get("key", {})
            
#             if idx_name == "userId_1" or (idx_key and "userId" in idx_key):
#                 userId_index = idx
#                 print(f"   Found userId index: {idx_name}")
#                 print(f"   Key: {idx_key}")
#                 print(f"   Unique: {idx.get('unique', False)}")
#                 print(f"   Sparse: {idx.get('sparse', False)}")
                
#                 is_sparse = idx.get("sparse", False)
#                 is_unique = idx.get("unique", False)
                
#                 if is_sparse and is_unique and not force:
#                     print("\n✅ Index is already sparse and unique - no action needed!")
#                     return True
#                 else:
#                     print(f"\n❌ Index is NOT sparse (sparse={is_sparse}, unique={is_unique})")
#                     break
        
#         if not userId_index:
#             print("   No userId index found - will create new one")
        
#         # Drop existing userId index
#         if userId_index:
#             print(f"\n🗑️  Dropping existing userId index...")
#             idx_name = userId_index.get("name", "userId_1")
            
#             dropped = False
#             # Method 1: Drop by name
#             try:
#                 await users_collection.drop_index(idx_name)
#                 print(f"   ✓ Dropped index by name: {idx_name}")
#                 dropped = True
#             except Exception as e:
#                 print(f"   ⚠ Drop by name failed: {e}")
                
#                 # Method 2: Drop by key pattern
#                 try:
#                     await users_collection.drop_index([("userId", 1)])
#                     print(f"   ✓ Dropped index by key pattern")
#                     dropped = True
#                 except Exception as e2:
#                     print(f"   ⚠ Drop by key pattern failed: {e2}")
            
#             if not dropped:
#                 print(f"\n❌ CRITICAL: Could not drop existing index!")
#                 print(f"   This usually means:")
#                 print(f"   1. Backend server is still running (STOP IT FIRST)")
#                 print(f"   2. MongoDB connection issue")
#                 print(f"   3. Index is locked")
#                 return False
            
#             # Wait for index to be fully dropped
#             await asyncio.sleep(1)
        
#         # Create sparse unique index
#         print(f"\n🔧 Creating sparse unique index on userId...")
#         try:
#             await users_collection.create_index(
#                 "userId",
#                 unique=True,
#                 sparse=True,
#                 name="userId_1"
#             )
#             print("   ✅ Created sparse unique index on userId")
#         except Exception as e:
#             print(f"   ❌ Error creating index: {e}")
#             return False
        
#         # Verify the new index
#         print(f"\n✅ Verifying new index...")
#         final_indexes = await users_collection.list_indexes().to_list(length=None)
#         for idx in final_indexes:
#             if idx.get("name") == "userId_1" or (idx.get("key") and "userId" in idx.get("key", {})):
#                 is_sparse = idx.get("sparse", False)
#                 is_unique = idx.get("unique", False)
                
#                 if is_sparse and is_unique:
#                     print(f"   ✅ SUCCESS: Index is sparse and unique!")
#                     print(f"   Name: {idx.get('name')}")
#                     print(f"   Key: {idx.get('key')}")
#                     print(f"   Unique: {is_unique}")
#                     print(f"   Sparse: {is_sparse}")
#                     print(f"\n✅ Index fix complete! You can now:")
#                     print(f"   1. Restart your backend server")
#                     print(f"   2. Create multiple users with userId: null")
#                     return True
#                 else:
#                     print(f"   ❌ FAILED: Index exists but is not sparse/unique")
#                     print(f"   Sparse: {is_sparse}, Unique: {is_unique}")
#                     return False
        
#         print(f"\n⚠️  WARNING: Could not verify index after creation")
#         return False
        
#     except Exception as e:
#         print(f"\n❌ ERROR: {e}")
#         return False
    
#     finally:
#         if 'client' in locals():
#             client.close()

# async def check_and_fix_index_if_needed(users_collection):
#     """
#     Check if userId index is sparse, and fix it if not
#     Returns True if index is sparse (or was fixed), False otherwise
#     """
#     try:
#         indexes = await users_collection.list_indexes().to_list(length=None)
#         userId_index = None
        
#         for idx in indexes:
#             idx_name = idx.get("name", "")
#             idx_key = idx.get("key", {})
            
#             if idx_name == "userId_1" or (idx_key and "userId" in idx_key):
#                 userId_index = idx
#                 is_sparse = idx.get("sparse", False)
#                 is_unique = idx.get("unique", False)
                
#                 if is_sparse and is_unique:
#                     return True  # Index is correct
#                 else:
#                     print(f"\n⚠️  WARNING: userId index is NOT sparse!")
#                     print(f"   Current: sparse={is_sparse}, unique={is_unique}")
#                     print(f"   This will cause duplicate key errors.")
#                     print(f"\n   Attempting to fix automatically...")
                    
#                     # Try to drop and recreate
#                     idx_name_to_drop = idx.get("name", "userId_1")
#                     dropped = False
                    
#                     try:
#                         await users_collection.drop_index(idx_name_to_drop)
#                         print(f"   ✓ Dropped non-sparse index")
#                         dropped = True
#                     except Exception as e:
#                         print(f"   ⚠ Could not drop index: {e}")
#                         print(f"   This usually means the backend server is running.")
#                         print(f"   Please:")
#                         print(f"   1. Stop the backend server")
#                         print(f"   2. Run: python mongo.py fix-index")
#                         print(f"   3. Then try adding the user again")
#                         return False
                    
#                     if dropped:
#                         # Wait a moment
#                         await asyncio.sleep(1)
                        
#                         # Create sparse index
#                         try:
#                             await users_collection.create_index(
#                                 "userId",
#                                 unique=True,
#                                 sparse=True,
#                                 name="userId_1"
#                             )
#                             print(f"   ✅ Created sparse unique index")
#                             return True
#                         except Exception as e:
#                             print(f"   ❌ Failed to create sparse index: {e}")
#                             return False
        
#         # No userId index found - create it
#         if not userId_index:
#             print(f"\n⚠️  No userId index found. Creating sparse index...")
#             try:
#                 await users_collection.create_index(
#                     "userId",
#                     unique=True,
#                     sparse=True,
#                     name="userId_1"
#                 )
#                 print(f"   ✅ Created sparse unique index")
#                 return True
#             except Exception as e:
#                 print(f"   ❌ Failed to create index: {e}")
#                 return False
        
#         return True
#     except Exception as e:
#         print(f"   ⚠ Error checking index: {e}")
#         return False

# async def add_user(email: str, role: str, name: str = None, mongo_uri: str = None):
#     """
#     Add a user to the users collection
    
#     Args:
#         email: User email address
#         role: User role (developer, sales, user, viewer)
#         name: User name (optional, will be generated from email if not provided)
#         mongo_uri: MongoDB connection string (optional, uses env var if not provided)
#     """
#     # Get MongoDB URI from parameter or environment
#     if not mongo_uri:
#         mongo_uri = os.getenv("MONGODB_URI")
#         if not mongo_uri:
#             # Construct from individual env vars
#             db_username = os.getenv("DB_USERNAME", "admin")
#             db_password = os.getenv("DB_PASSWORD", "")
#             db_host = os.getenv("DB_HOST", "localhost")
#             db_port = os.getenv("DB_PORT", "27017")
#             mongo_authdb = os.getenv("MONGO_AUTHDB", "admin")
            
#             if db_password:
#                 import urllib.parse
#                 _u = urllib.parse.quote_plus(db_username)
#                 _p = urllib.parse.quote_plus(db_password)
#                 mongo_uri = f"mongodb://{_u}:{_p}@{db_host}:{db_port}/?authSource={mongo_authdb}"
#             else:
#                 mongo_uri = f"mongodb://{db_host}:{db_port}/"
    
#     if not mongo_uri:
#         print("❌ ERROR: MongoDB URI not found. Please provide MONGODB_URI in .env or as argument")
#         return False
    
#     try:
#         print("=" * 60)
#         print("Add User to MongoDB")
#         print("=" * 60)
#         print(f"\nConnecting to MongoDB...")
        
#         # Connect to MongoDB
#         client = AsyncIOMotorClient(mongo_uri)
#         db = client["firebase-roles"]
#         users_collection = db["users"]
        
#         # Check connection
#         await client.admin.command('ping')
#         print("✅ Connected to MongoDB successfully")
        
#         # Check and fix index if needed
#         index_ok = await check_and_fix_index_if_needed(users_collection)
#         if not index_ok:
#             print("\n❌ Cannot proceed - index fix required first")
#             return False
        
#         # Check if user already exists
#         existing = await users_collection.find_one({"email": email})
#         if existing:
#             print(f"\n⚠️  User with email {email} already exists!")
#             print(f"   Current role: {existing.get('role', 'N/A')}")
#             print(f"   Current userId: {existing.get('userId', 'null')}")
#             response = input("Do you want to update the role? (yes/no): ").strip().lower()
#             if response not in ['yes', 'y']:
#                 print("❌ Operation cancelled")
#                 return False
            
#             # Update existing user
#             await users_collection.update_one(
#                 {"email": email},
#                 {
#                     "$set": {
#                         "role": role,
#                         "updatedAt": datetime.utcnow()
#                     }
#                 }
#             )
#             print(f"✅ Updated user {email} to role: {role}")
#             return True
        
#         # Debug: Check how many users with userId: null exist
#         null_user_count = await users_collection.count_documents({"userId": None})
#         print(f"\n📊 Debug info:")
#         print(f"   Users with userId: null: {null_user_count}")
        
#         # Check indexes one more time before inserting
#         indexes = await users_collection.list_indexes().to_list(length=None)
#         for idx in indexes:
#             if "userId" in str(idx.get("key", {})):
#                 print(f"   userId index: sparse={idx.get('sparse', False)}, unique={idx.get('unique', False)}")
        
#         # Generate name from email if not provided
#         if not name:
#             email_prefix = email.split("@")[0]
#             name = email_prefix.replace(".", " ").replace("_", " ").replace("-", " ")
#             name = " ".join(word.capitalize() for word in name.split())
        
#         # Create user document
#         user_doc = {
#             "userId": None,  # Will be set when user authenticates
#             "email": email,
#             "name": name,
#             "role": role,
#             "assignedAgents": [],
#             "createdAt": datetime.utcnow(),
#             "updatedAt": datetime.utcnow()
#         }
        
#         # Insert user
#         try:
#             result = await users_collection.insert_one(user_doc)
#             print(f"\n✅ Successfully added user:")
#             print(f"   Email: {email}")
#             print(f"   Name: {name}")
#             print(f"   Role: {role}")
#             print(f"   MongoDB ID: {result.inserted_id}")
#             print(f"\n📝 Next steps:")
#             print(f"   1. User can now authenticate with Google Sign-In")
#             print(f"   2. After authentication, userId will be set to their Firebase UID")
#             print()
            
#             return True
#         except Exception as insert_error:
#             error_str = str(insert_error)
#             print(f"\n❌ INSERT ERROR: {insert_error}")
            
#             # If it's a duplicate key error, provide detailed diagnostics
#             if "E11000" in error_str or "duplicate key" in error_str.lower():
#                 print(f"\n🔍 DIAGNOSTICS:")
#                 print(f"   Error: {error_str}")
                
#                 # Check indexes again
#                 print(f"\n   Checking indexes...")
#                 indexes = await users_collection.list_indexes().to_list(length=None)
#                 for idx in indexes:
#                     if "userId" in str(idx.get("key", {})):
#                         print(f"   Index: {idx.get('name')}")
#                         print(f"     Key: {idx.get('key')}")
#                         print(f"     Sparse: {idx.get('sparse', False)}")
#                         print(f"     Unique: {idx.get('unique', False)}")
#                         print(f"     Full index: {idx}")
                
#                 # Check existing null users
#                 null_users = await users_collection.find({"userId": None}).to_list(length=10)
#                 print(f"\n   Existing users with userId: null ({len(null_users)}):")
#                 for u in null_users[:5]:
#                     print(f"     - {u.get('email')} (role: {u.get('role')})")
                
#                 print(f"\n   ⚠️  Even with sparse index, this error suggests:")
#                 print(f"      1. Index might not actually be sparse (check above)")
#                 print(f"      2. There might be a different unique constraint")
#                 print(f"      3. MongoDB might need a restart")
#                 print(f"\n   Try running: python mongo.py fix-index --force")
            
#             return False
        
#     except Exception as e:
#         print(f"\n❌ ERROR: {e}")
#         import traceback
#         traceback.print_exc()
#         return False
    
#     finally:
#         if 'client' in locals():
#             client.close()

# async def main():
#     """Main entry point"""
#     parser = argparse.ArgumentParser(description='MongoDB Users Collection Utility')
#     subparsers = parser.add_subparsers(dest='command', help='Command to execute')
    
#     # Clear command
#     clear_parser = subparsers.add_parser('clear', help='Clear users collection and recreate indexes')
#     clear_parser.add_argument(
#         '--uri',
#         type=str,
#         help='MongoDB connection URI (overrides MONGODB_URI env var)'
#     )
#     clear_parser.add_argument(
#         '--keep-indexes',
#         action='store_true',
#         help='Keep existing indexes (only clear data)'
#     )
    
#     # Add user command
#     add_parser = subparsers.add_parser('add', help='Add a user to the collection')
#     add_parser.add_argument('email', type=str, help='User email address')
#     add_parser.add_argument('role', type=str, choices=['developer', 'sales', 'user', 'viewer'], help='User role')
#     add_parser.add_argument('--name', type=str, help='User name (optional, generated from email if not provided)')
#     add_parser.add_argument(
#         '--uri',
#         type=str,
#         help='MongoDB connection URI (overrides MONGODB_URI env var)'
#     )
    
#     # Fix index command
#     fix_parser = subparsers.add_parser('fix-index', help='Fix userId index (make it sparse) - STOP SERVER FIRST!')
#     fix_parser.add_argument(
#         '--uri',
#         type=str,
#         help='MongoDB connection URI (overrides MONGODB_URI env var)'
#     )
#     fix_parser.add_argument(
#         '--force',
#         action='store_true',
#         help='Force recreate index even if it appears correct'
#     )
    
#     args = parser.parse_args()
    
#     if args.command == 'clear':
#         success = await clear_users_collection(
#             mongo_uri=args.uri,
#             drop_indexes=not args.keep_indexes
#         )
#         sys.exit(0 if success else 1)
#     elif args.command == 'add':
#         success = await add_user(
#             email=args.email,
#             role=args.role,
#             name=args.name,
#             mongo_uri=args.uri
#         )
#         sys.exit(0 if success else 1)
#     elif args.command == 'fix-index':
#         success = await fix_userid_index(
#             mongo_uri=args.uri,
#             force=args.force
#         )
#         sys.exit(0 if success else 1)
#     else:
#         parser.print_help()
#         sys.exit(1)

# if __name__ == "__main__":
#     asyncio.run(main())




"""
One-time migration script to fix viewer sessions schema
Run this ONCE with the server STOPPED to fix all existing sessions

Usage: python migrate_viewer_sessions.py
"""

import os
import sys
from datetime import datetime, timedelta
from motor.motor_asyncio import AsyncIOMotorClient
import asyncio
from dotenv import load_dotenv

load_dotenv()

# MongoDB Configuration
MONGODB_URI = os.getenv("MONGODB_URI")
if not MONGODB_URI:
    DB_USERNAME = os.getenv("DB_USERNAME")
    DB_PASSWORD = os.getenv("DB_PASSWORD")
    DB_HOST = os.getenv("DB_HOST")
    DB_PORT = os.getenv("DB_PORT")
    DB_NAME = os.getenv("DB_NAME")
    MONGO_AUTHDB = os.getenv("MONGO_AUTHDB", "admin")
    
    import urllib.parse
    _u = urllib.parse.quote_plus(DB_USERNAME)
    _p = urllib.parse.quote_plus(DB_PASSWORD)
    MONGODB_URI = f"mongodb://{_u}:{_p}@{DB_HOST}:{DB_PORT}/{DB_NAME}?authSource={MONGO_AUTHDB}"

MONGO_COLLECTION_VIEWER_SESSIONS = "viewer_sessions"
VIEWER_SESSION_TTL_MINUTES = 30

def parse_datetime(value):
    """Parse datetime from various formats"""
    if isinstance(value, datetime):
        if value.tzinfo is not None:
            return value.replace(tzinfo=None)
        return value
    
    if isinstance(value, str) and value:
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
            if parsed.tzinfo is not None:
                parsed = parsed.replace(tzinfo=None)
            return parsed
        except Exception as e:
            print(f"Failed to parse datetime string '{value}': {e}")
            return None
    
    return None

async def migrate_sessions():
    """Migrate all viewer sessions to new schema"""
    
    print("=" * 80)
    print("VIEWER SESSIONS MIGRATION SCRIPT")
    print("=" * 80)
    print(f"Connecting to MongoDB: {MONGODB_URI.split('@')[0] if '@' in MONGODB_URI else '***'}@***")
    
    # Connect to MongoDB
    client = AsyncIOMotorClient(MONGODB_URI)
    roles_db = client["firebase-roles"]
    viewer_sessions = roles_db[MONGO_COLLECTION_VIEWER_SESSIONS]
    
    print(f"Connected to database: firebase-roles")
    print(f"Collection: {MONGO_COLLECTION_VIEWER_SESSIONS}")
    print()
    
    # Count total sessions
    total_sessions = await viewer_sessions.count_documents({})
    print(f"Total sessions found: {total_sessions}")
    
    if total_sessions == 0:
        print("No sessions to migrate. Exiting.")
        client.close()
        return
    
    # Ask for confirmation
    print()
    print("⚠️  WARNING: This will modify all viewer sessions in the database.")
    confirm = input("Do you want to proceed? (yes/no): ").strip().lower()
    
    if confirm != "yes":
        print("Migration cancelled.")
        client.close()
        return
    
    print()
    print("Starting migration...")
    print("-" * 80)
    
    # Fetch all sessions
    cursor = viewer_sessions.find({})
    sessions_list = await cursor.to_list(length=None)
    
    migrated_count = 0
    error_count = 0
    already_migrated_count = 0
    
    now = datetime.utcnow()
    
    for session in sessions_list:
        session_id = session.get("sessionId", "unknown")
        schema_version = session.get("schemaVersion", 1)
        
        try:
            # Check if already migrated
            if schema_version == 2:
                # Verify datetime fields are correct type
                expires_at = session.get("expiresAt")
                created_at = session.get("createdAt")
                
                if isinstance(expires_at, datetime) and isinstance(created_at, datetime):
                    already_migrated_count += 1
                    print(f"✓ Session {session_id} already migrated (schema v2)")
                    continue
                else:
                    print(f"⚠ Session {session_id} has schema v2 but invalid datetime types, fixing...")
            
            # Parse datetime fields
            created_at = parse_datetime(session.get("createdAt"))
            expires_at = parse_datetime(session.get("expiresAt"))
            last_accessed_at = parse_datetime(session.get("lastAccessedAt"))
            last_extended_at = parse_datetime(session.get("lastExtendedAt"))
            
            # Fix missing datetime fields
            if not created_at:
                print(f"  ⚠ Missing createdAt, using current time")
                created_at = now
            
            if not expires_at:
                print(f"  ⚠ Missing expiresAt, setting to createdAt + 30 minutes")
                expires_at = created_at + timedelta(minutes=VIEWER_SESSION_TTL_MINUTES)
            
            if not last_accessed_at:
                last_accessed_at = created_at
            
            # Calculate base TTL and extensions
            base_ttl = session.get("baseTtlMinutes", VIEWER_SESSION_TTL_MINUTES)
            
            # Calculate total extended minutes from legacy extensions array
            total_extended = 0
            extension_count = 0
            extensions = session.get("extensions", [])
            
            if isinstance(extensions, list):
                for ext in extensions:
                    if isinstance(ext, dict):
                        minutes = ext.get("minutes", 0)
                        if isinstance(minutes, int) and minutes > 0:
                            total_extended += minutes
                            extension_count += 1
                        
                        # Extract lastExtendedAt if not set
                        if not last_extended_at:
                            ext_at = parse_datetime(ext.get("extendedAt"))
                            if ext_at:
                                last_extended_at = ext_at
            
            # Get lastExtendedBy
            last_extended_by = session.get("lastExtendedBy")
            if not last_extended_by and extensions and isinstance(extensions, list):
                for ext in reversed(extensions):
                    if isinstance(ext, dict) and ext.get("extendedBy"):
                        last_extended_by = ext.get("extendedBy")
                        break
            
            # Build update document
            update_doc = {
                "$set": {
                    "schemaVersion": 2,
                    "createdAt": created_at,
                    "expiresAt": expires_at,
                    "lastAccessedAt": last_accessed_at,
                    "baseTtlMinutes": base_ttl,
                    "extensionCount": extension_count,
                    "totalExtendedMinutes": total_extended,
                    "lastExtendedAt": last_extended_at,
                    "lastExtendedBy": last_extended_by,
                },
                "$unset": {
                    "extensions": "",
                    "events": "",
                    "contentAccessed": "",
                    "status": "",
                    "extended": "",
                    "totalDuration": "",
                }
            }
            
            # Update session
            await viewer_sessions.update_one(
                {"sessionId": session_id},
                update_doc
            )
            
            migrated_count += 1
            status = "EXPIRED" if now >= expires_at else "ACTIVE"
            extended_info = f", {extension_count} extensions ({total_extended} min)" if extension_count > 0 else ""
            print(f"✓ Migrated {session_id}: {status}{extended_info}")
            
        except Exception as e:
            error_count += 1
            print(f"✗ Error migrating {session_id}: {str(e)}")
    
    print("-" * 80)
    print()
    print("MIGRATION SUMMARY")
    print("=" * 80)
    print(f"Total sessions:        {total_sessions}")
    print(f"Already migrated:      {already_migrated_count}")
    print(f"Newly migrated:        {migrated_count}")
    print(f"Errors:                {error_count}")
    print("=" * 80)
    
    if error_count > 0:
        print()
        print("⚠️  WARNING: Some sessions failed to migrate. Check errors above.")
    elif migrated_count > 0:
        print()
        print("✓ Migration completed successfully!")
    else:
        print()
        print("✓ All sessions were already migrated.")
    
    # Close connection
    client.close()

if __name__ == "__main__":
    print()
    asyncio.run(migrate_sessions())
    print()