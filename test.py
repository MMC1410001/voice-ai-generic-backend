#!/usr/bin/env python3
"""
Test script to verify agents collection in MongoDB

This script:
1. Connects to MongoDB using the same configuration as acmevoice_generic_backend
2. Lists all agents in the agents collection
3. Shows detailed information about each agent
4. Tests creating a sample agent (optional)
5. Verifies agent retrieval by agentId

Usage:
    python test_agents_collection.py
"""

import os
import sys
from dotenv import load_dotenv
from pymongo import MongoClient
from datetime import datetime
from typing import Optional, Dict, Any
import json

# Load environment variables
load_dotenv()

# MongoDB Configuration (same as main.py)
MONGO_URI = os.getenv("MONGO_URI")
MONGO_COLLECTION_AGENTS = "agents"

# Colors for terminal output
class Colors:
    HEADER = '\033[95m'
    OKBLUE = '\033[94m'
    OKCYAN = '\033[96m'
    OKGREEN = '\033[92m'
    WARNING = '\033[93m'
    FAIL = '\033[91m'
    ENDC = '\033[0m'
    BOLD = '\033[1m'
    UNDERLINE = '\033[4m'

def print_header(text: str):
    """Print formatted header"""
    print(f"\n{Colors.HEADER}{Colors.BOLD}{'=' * 80}{Colors.ENDC}")
    print(f"{Colors.HEADER}{Colors.BOLD}{text.center(80)}{Colors.ENDC}")
    print(f"{Colors.HEADER}{Colors.BOLD}{'=' * 80}{Colors.ENDC}\n")

def print_success(text: str):
    """Print success message"""
    print(f"{Colors.OKGREEN}✅ {text}{Colors.ENDC}")

def print_error(text: str):
    """Print error message"""
    print(f"{Colors.FAIL}❌ {text}{Colors.ENDC}")

def print_warning(text: str):
    """Print warning message"""
    print(f"{Colors.WARNING}⚠️  {text}{Colors.ENDC}")

def print_info(text: str):
    """Print info message"""
    print(f"{Colors.OKCYAN}ℹ️  {text}{Colors.ENDC}")

def test_connection():
    """Test MongoDB connection"""
    print_header("Testing MongoDB Connection")
    
    if not MONGO_URI:
        print_error("MONGO_URI environment variable is not set!")
        print_info("Please set MONGO_URI in your .env file")
        return None, None
    
    try:
        # Extract database name from URI
        db_name = MONGO_URI.split('/')[-1].split('?')[0] or "mydb"
        # Mask credentials in URI for logging
        uri_for_log = MONGO_URI
        if '@' in uri_for_log:
            parts = uri_for_log.split('@')
            if len(parts) == 2:
                uri_for_log = f"mongodb://***@{parts[1]}"
        print_info(f"MongoDB URI: {uri_for_log}")
        print_info(f"Database name: {Colors.BOLD}{db_name}{Colors.ENDC}")
        print_info(f"Collection name: {MONGO_COLLECTION_AGENTS}")
        
        # Important: Check if this matches generic_acmevoice configuration
        print_warning(f"⚠️  IMPORTANT: Make sure generic_acmevoice AGENTS_MONGO_URI points to the same database!")
        print_info(f"   generic_acmevoice should use: database={db_name}, collection={MONGO_COLLECTION_AGENTS}")
        
        # Connect to MongoDB
        client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=5000)
        
        # Test connection
        client.admin.command('ping')
        print_success("Successfully connected to MongoDB")
        
        # Get database and collection
        db = client[db_name]
        collection = db[MONGO_COLLECTION_AGENTS]
        
        return client, collection
        
    except Exception as e:
        print_error(f"Failed to connect to MongoDB: {e}")
        return None, None

def list_all_agents(collection):
    """List all agents in the collection"""
    print_header("Listing All Agents")
    
    try:
        # Count total agents
        total_count = collection.count_documents({})
        print_info(f"Total agents in collection: {total_count}")
        
        if total_count == 0:
            print_warning("No agents found in the collection!")
            print_info("This means either:")
            print_info("  1. No agents have been created yet")
            print_info("  2. Agents are stored in a different database/collection")
            print_info("  3. Database connection is pointing to wrong location")
            print_info("")
            print_warning("⚠️  If you're trying to use agents with generic_acmevoice:")
            print_info("   - Make sure agents are created via POST /api/agents")
            print_info("   - Verify generic_acmevoice AGENTS_MONGO_URI matches this database")
            print_info("   - Check that both services use the same MONGO_URI")
            return []
        
        # Get all agents
        agents = list(collection.find({}).sort("createdAt", -1))
        print_success(f"Found {len(agents)} agent(s)\n")
        
        # Display each agent
        for idx, agent in enumerate(agents, 1):
            print(f"{Colors.BOLD}{Colors.OKBLUE}Agent #{idx}:{Colors.ENDC}")
            print(f"  {Colors.BOLD}agentId:{Colors.ENDC} {agent.get('agentId', 'N/A')}")
            print(f"  {Colors.BOLD}name:{Colors.ENDC} {agent.get('name', 'N/A')}")
            print(f"  {Colors.BOLD}description:{Colors.ENDC} {agent.get('description', 'N/A')[:100]}...")
            print(f"  {Colors.BOLD}language:{Colors.ENDC} {agent.get('language', 'N/A')}")
            print(f"  {Colors.BOLD}voice:{Colors.ENDC} {agent.get('voice', 'N/A')}")
            print(f"  {Colors.BOLD}speed:{Colors.ENDC} {agent.get('speed', 'N/A')}")
            print(f"  {Colors.BOLD}temperature:{Colors.ENDC} {agent.get('temperature', 'N/A')}")
            
            # Show prompt preview
            base_prompt = agent.get('basePrompt', '')
            if base_prompt:
                prompt_preview = base_prompt[:150] + "..." if len(base_prompt) > 150 else base_prompt
                print(f"  {Colors.BOLD}basePrompt:{Colors.ENDC} {prompt_preview}")
            else:
                print(f"  {Colors.BOLD}basePrompt:{Colors.ENDC} {Colors.WARNING}(empty){Colors.ENDC}")
            
            # Show greeting preview
            greeting = agent.get('greeting', '')
            if greeting:
                greeting_preview = greeting[:100] + "..." if len(greeting) > 100 else greeting
                print(f"  {Colors.BOLD}greeting:{Colors.ENDC} {greeting_preview}")
            else:
                print(f"  {Colors.BOLD}greeting:{Colors.ENDC} {Colors.WARNING}(empty){Colors.ENDC}")
            
            # Show guardrails preview
            guardrails = agent.get('guardrails', '')
            if guardrails:
                guardrails_preview = guardrails[:100] + "..." if len(guardrails) > 100 else guardrails
                print(f"  {Colors.BOLD}guardrails:{Colors.ENDC} {guardrails_preview}")
            else:
                print(f"  {Colors.BOLD}guardrails:{Colors.ENDC} {Colors.WARNING}(empty){Colors.ENDC}")
            
            print(f"  {Colors.BOLD}companyName:{Colors.ENDC} {agent.get('companyName', 'N/A')}")
            print(f"  {Colors.BOLD}companyProfile:{Colors.ENDC} {agent.get('companyProfile', 'N/A')[:100] if agent.get('companyProfile') else 'N/A'}...")
            
            # Timestamps
            created_at = agent.get('createdAt')
            updated_at = agent.get('updatedAt')
            if created_at:
                print(f"  {Colors.BOLD}createdAt:{Colors.ENDC} {created_at}")
            if updated_at:
                print(f"  {Colors.BOLD}updatedAt:{Colors.ENDC} {updated_at}")
            
            print()  # Empty line between agents
        
        return agents
        
    except Exception as e:
        print_error(f"Error listing agents: {e}")
        return []

def test_find_agent_by_id(collection, agent_id: str):
    """Test finding an agent by agentId"""
    print_header(f"Testing Agent Retrieval by ID: {agent_id}")
    
    try:
        # Try as string
        agent = collection.find_one({"agentId": agent_id})
        if agent:
            print_success(f"Found agent with agentId (string): {agent_id}")
            print(f"  Name: {agent.get('name', 'N/A')}")
            return agent
        
        # Try as integer if agent_id is numeric
        if agent_id.isdigit():
            agent = collection.find_one({"agentId": int(agent_id)})
            if agent:
                print_success(f"Found agent with agentId (integer): {agent_id}")
                print(f"  Name: {agent.get('name', 'N/A')}")
                return agent
        
        print_error(f"Agent with agentId '{agent_id}' not found")
        print_info("This could mean:")
        print_info("  1. The agentId doesn't exist")
        print_info("  2. The agentId is stored in a different format (string vs integer)")
        print_info("  3. The agent is in a different database/collection")
        return None
        
    except Exception as e:
        print_error(f"Error finding agent: {e}")
        return None

def test_create_sample_agent(collection):
    """Test creating a sample agent (optional)"""
    print_header("Testing Agent Creation")
    
    response = input(f"{Colors.WARNING}Do you want to create a test agent? (y/n): {Colors.ENDC}")
    if response.lower() != 'y':
        print_info("Skipping agent creation test")
        return None
    
    try:
        # Generate unique agentId using timestamp
        agent_id = str(int(datetime.now().timestamp() * 1000))
        
        # Create sample agent document
        agent_doc = {
            "agentId": agent_id,
            "name": "Test Agent",
            "description": "This is a test agent created by test_agents_collection.py",
            "language": "en-IN",
            "voice": "en-IN-Chirp3-HD-Sulafat",
            "speed": 1.0,
            "temperature": 0.0,
            "basePrompt": "You are a helpful AI assistant. Be friendly and professional.",
            "greeting": "Hello! I'm a test agent. How can I help you?",
            "guardrails": "Be respectful and professional at all times.",
            "companyName": "Test Company",
            "companyProfile": "This is a test company profile.",
            "createdAt": datetime.utcnow(),
            "updatedAt": datetime.utcnow()
        }
        
        # Insert into MongoDB
        result = collection.insert_one(agent_doc)
        print_success(f"Test agent created successfully!")
        print(f"  agentId: {agent_id}")
        print(f"  MongoDB _id: {result.inserted_id}")
        
        # Verify the agent was saved
        verify_agent = collection.find_one({"agentId": agent_id})
        if verify_agent:
            print_success("Verified: Agent exists in database")
        else:
            print_error("WARNING: Agent was inserted but cannot be found!")
        
        return agent_doc
        
    except Exception as e:
        print_error(f"Error creating test agent: {e}")
        return None

def check_collection_indexes(collection):
    """Check indexes on the agents collection"""
    print_header("Checking Collection Indexes")
    
    try:
        indexes = collection.list_indexes()
        index_list = list(indexes)
        
        if not index_list:
            print_warning("No indexes found on agents collection")
        else:
            print_success(f"Found {len(index_list)} index(es):")
            for idx in index_list:
                print(f"  - {idx.get('name', 'unnamed')}: {idx.get('key', {})}")
                if idx.get('unique'):
                    print(f"    {Colors.OKGREEN}(unique){Colors.ENDC}")
        
    except Exception as e:
        print_error(f"Error checking indexes: {e}")

def export_agent_to_json(agent: Dict[str, Any], filename: Optional[str] = None):
    """Export agent to JSON file"""
    if not agent:
        return
    
    if not filename:
        agent_id = agent.get('agentId', 'unknown')
        filename = f"agent_{agent_id}.json"
    
    try:
        # Convert datetime objects to ISO strings
        agent_export = agent.copy()
        if '_id' in agent_export:
            agent_export['_id'] = str(agent_export['_id'])
        if 'createdAt' in agent_export and isinstance(agent_export['createdAt'], datetime):
            agent_export['createdAt'] = agent_export['createdAt'].isoformat()
        if 'updatedAt' in agent_export and isinstance(agent_export['updatedAt'], datetime):
            agent_export['updatedAt'] = agent_export['updatedAt'].isoformat()
        
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(agent_export, f, indent=2, ensure_ascii=False)
        
        print_success(f"Agent exported to: {filename}")
        
    except Exception as e:
        print_error(f"Error exporting agent: {e}")

def main():
    """Main test function"""
    print_header("Agents Collection Test Script")
    print_info("This script tests the agents collection in MongoDB")
    print_info("It uses the same configuration as acmevoice_generic_backend\n")
    
    # Test connection
    client, collection = test_connection()
    if client is None or collection is None:
        print_error("Cannot proceed without database connection")
        sys.exit(1)
    
    try:
        # Check indexes
        check_collection_indexes(collection)
        
        # List all agents
        agents = list_all_agents(collection)
        
        # Test finding specific agent if provided
        if len(sys.argv) > 1:
            agent_id = sys.argv[1]
            test_find_agent_by_id(collection, agent_id)
        elif agents:
            # Test finding the first agent
            first_agent_id = agents[0].get('agentId')
            if first_agent_id:
                test_find_agent_by_id(collection, str(first_agent_id))
        
        # Optional: Test creating a sample agent
        if len(agents) == 0:
            print_warning("No agents found. You may want to create a test agent.")
            test_create_sample_agent(collection)
        
        # Summary
        print_header("Test Summary")
        total_agents = collection.count_documents({})
        print_info(f"Total agents in collection: {total_agents}")
        
        if total_agents > 0:
            print_success("✅ Agents collection is working correctly!")
            print_info("You can use this agentId in generic_acmevoice to test agent configuration loading")
        else:
            print_warning("⚠️  Agents collection is empty!")
            print_info("Create agents via POST /api/agents endpoint or use the frontend")
        
    except KeyboardInterrupt:
        print_warning("\nTest interrupted by user")
    except Exception as e:
        print_error(f"Unexpected error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        if client:
            client.close()
            print_info("Database connection closed")

if __name__ == "__main__":
    main()

