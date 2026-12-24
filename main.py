# ============================================================================
#IMPORTS AND SETUP
# ============================================================================

from fastapi import FastAPI, HTTPException, Query, Depends, Header
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from datetime import datetime, timedelta
import os
import secrets
import hashlib
from datetime import timezone, timedelta
from dotenv import load_dotenv
import uvicorn
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct, HnswConfigDiff, Filter, FieldCondition, MatchValue
from motor.motor_asyncio import AsyncIOMotorClient  # MongoDB async driver (Motor)
import google.generativeai as genai
import logging
from firebase import verify_id_token, get_user_by_uid



load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# ============================================================================
#  CONFIGURATION AND SETTINGS
# ============================================================================

# MongoDB Configuration - Use environment variables from .env
# Supports both individual credentials and MONGODB_URI
DB_USERNAME = os.getenv("DB_USERNAME")
DB_PASSWORD = os.getenv("DB_PASSWORD")
DB_HOST = os.getenv("DB_HOST")
DB_PORT = os.getenv("DB_PORT")
# Get DB_NAME from environment - will be extracted from URI if present
_DB_NAME_ENV = os.getenv("DB_NAME")  # Default database name
MONGO_AUTHDB = os.getenv("MONGO_AUTHDB", "admin")

# Try to use MONGODB_URI from environment, otherwise construct from individual credentials
MONGODB_URI = os.getenv("MONGODB_URI")
DB_NAME = _DB_NAME_ENV  # Initialize with environment value

if MONGODB_URI:
    # Parse the URI to check if it has a database name
    # Format: mongodb://user:pass@host:port/dbname?authSource=admin
    # Or: mongodb://user:pass@host:port/?authSource=admin (no database)
    
    # Check if URI has a database name (after the last / and before ?)
    if '@' in MONGODB_URI:
        # Split at @ to get credentials and host/db part
        parts_after_at = MONGODB_URI.split('@', 1)[1]
        if '/' in parts_after_at:
            # Split host:port and dbname?query
            host_and_rest = parts_after_at.split('/', 1)
            if len(host_and_rest) == 2:
                host_port = host_and_rest[0]
                db_and_query = host_and_rest[1]
                # Check if db_and_query starts with ? (no database name)
                if db_and_query.startswith('?'):
                    # No database name, add it
                    query_part = db_and_query
                    credentials_part = MONGODB_URI.split('@')[0]
                    MONGO_URI = f"{credentials_part}@{host_port}/{DB_NAME}{query_part}"
                else:
                    # Database name exists, extract it and update DB_NAME
                    db_part = db_and_query.split('?')[0]
                    if db_part:
                        DB_NAME = db_part  # Update DB_NAME with extracted value
                    MONGO_URI = MONGODB_URI
            else:
                # Fallback: construct from credentials
                import urllib.parse
                _u = urllib.parse.quote_plus(DB_USERNAME)
                _p = urllib.parse.quote_plus(DB_PASSWORD)
                MONGO_URI = f"mongodb://{_u}:{_p}@{DB_HOST}:{DB_PORT}/{DB_NAME}?authSource={MONGO_AUTHDB}"
        else:
            # No / after @, add database name
            credentials_part = MONGODB_URI.split('@')[0]
            MONGO_URI = f"{credentials_part}@{parts_after_at}/{DB_NAME}?authSource={MONGO_AUTHDB}"
    else:
        # Invalid URI format, construct from credentials
        import urllib.parse
        _u = urllib.parse.quote_plus(DB_USERNAME)
        _p = urllib.parse.quote_plus(DB_PASSWORD)
        MONGO_URI = f"mongodb://{_u}:{_p}@{DB_HOST}:{DB_PORT}/{DB_NAME}?authSource={MONGO_AUTHDB}"
else:
    # Use MONGO_URI directly if provided (backward compatibility)
    MONGO_URI = os.getenv("MONGO_URI")
    if not MONGO_URI:
        # Construct URI from individual credentials
        import urllib.parse
        _u = urllib.parse.quote_plus(DB_USERNAME)
        _p = urllib.parse.quote_plus(DB_PASSWORD)
        MONGO_URI = f"mongodb://{_u}:{_p}@{DB_HOST}:{DB_PORT}/{DB_NAME}?authSource={MONGO_AUTHDB}"
    else:
        # MONGO_URI provided, extract database name if present
        uri_parts = MONGO_URI.split('/')
        if len(uri_parts) > 3:
            db_part = uri_parts[-1].split('?')[0]
            if db_part:
                DB_NAME = db_part  # Update DB_NAME with extracted value

# MongoDB Configuration - Call Logs Database (Separate Connection)
# Used for: Call analytics and transcript data
# MONGO_URI_CALLLOGS = os.getenv("MONGO_URI_CALLLOGS")

# ============================================================================
#  COLLECTION NAMES CONFIGURATION
#  All collection names are defined here for easy management
# ============================================================================

# MongoDB Collection Names
MONGO_COLLECTION_ACMEVOICE_GENERIC = "acmevoice_generic"  # Main generic data collection
MONGO_COLLECTION_USER_SETTINGS = "user_settings"     # User preferences and settings
MONGO_COLLECTION_AGENTS = "agents"                    # Agent configurations
# MONGO_COLLECTION_CALL_LOGS = "call_logs"             # Call logs (in separate database)
MONGO_COLLECTION_VIEWER_SESSIONS = "viewer_sessions"
MONGO_COLLECTION_VIEWER_SESSION_EVENTS = "viewer_session_events"

MONGO_COLLECTION_AGENT_SESSIONS = "acmevoice_agent_sessions"  # Agent conversation sessions  # Viewer session data

# Qdrant Collection Names (using HNSW indexing for fast similarity search)
QDRANT_COLLECTION_DOCUMENTS = "documents"            # Knowledge base documents
QDRANT_COLLECTION_PRODUCT_CATALOG = "product_catalog" # Product catalog files (vectorized)

# Legacy variable names for backward compatibility
COLLECTION_NAME = MONGO_COLLECTION_ACMEVOICE_GENERIC
QDRANT_COLLECTION = QDRANT_COLLECTION_DOCUMENTS

MONGO_COLLECTION = os.getenv("MONGO_COLLECTION", MONGO_COLLECTION_AGENT_SESSIONS)

# Qdrant Vector Database Configuration
# Used for: Knowledge base with HNSW indexing
QDRANT_URL = os.getenv("QDRANT_URL")

# Used for: Text embeddings (768D) and text generation (Currently using 1536 Dimensional Model ----- replace with 768 Dimensional Model when available)
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# Validate critical configuration
# Ensure essential services are configured before starting
if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY environment variable is required")
if not MONGO_URI:
    raise ValueError("MONGO_URI environment variable is required")

# Configure Gemini API with API key from environment
genai.configure(api_key=GEMINI_API_KEY)

# Initialize Qdrant client for vector database operations
qdrant_client = QdrantClient(url=QDRANT_URL)

# Global variables for MongoDB connections (initialized in startup event)
main_db_client = None  # Main database client
# calllogs_db_client = None  # Call logs database client
roles_db_client = None  # Roles database client
main_db = None  # Main database instance
# calllogs_db = None  # Call logs database instance
roles_db = None  # Firebase roles database instance (firebase-roles)

# ============================================================================
#  PYDANTIC MODELS FOR REQUEST/RESPONSE VALIDATION
# ============================================================================

# Qdrant Document Models
class DocumentCreate(BaseModel):
    """Request model for creating new knowledge base document"""
    title: str = Field(..., description="Document title")
    description: str = Field(..., description="Document content/description")
    agentId: str = Field(..., description="Agent ID to associate document with (required)")

class DocumentUpdate(BaseModel):
    """Request model for updating existing document"""
    title: str = Field(..., description="Updated document title")
    description: str = Field(..., description="Updated document content")
    agentId: Optional[str] = Field(None, description="Agent ID to associate document with")

class SearchRequest(BaseModel):
    """Request model for vector similarity search"""
    query: str = Field(..., description="Search query text")
    limit: int = Field(default=5, ge=1, le=100, description="Number of results to return")
    agentId: str = Field(..., description="Agent ID to filter search results (required)")

# User Settings Models (MongoDB-based, replacing Redis)
class LanguageSet(BaseModel):
    """Set user language preference"""
    userId: str = Field(..., description="Unique user identifier")
    language: str = Field(..., description="Language code (e.g., en-US, ar-XA)")

class VoiceSet(BaseModel):
    """Set user voice preference"""
    userId: str = Field(..., description="Unique user identifier")
    voice: str = Field(..., description="Voice model identifier")

class ConfigurationSet(BaseModel):
    """Set multiple user configuration fields"""
    userId: str = Field(..., description="Unique user identifier")
    language: Optional[str] = Field(None, description="Language code")
    voice: Optional[str] = Field(None, description="Voice model")
    basePrompt: Optional[str] = Field(None, description="AI agent base prompt")
    greetingMessage: Optional[str] = Field(None, description="Initial greeting message")
    guardrails: Optional[str] = Field(None, description="Safety guidelines and boundaries")

# Gemini AI Models
class GeminiSummaryRequest(BaseModel):
    """Request model for generating text summaries"""
    prompt: str = Field(..., description="Prompt text for summary generation", min_length=1)
    
    class Config:
        # Allow extra fields to be ignored (makes it more flexible)
        extra = "ignore"

class GeminiSummaryResponse(BaseModel):
    """Response model for generated summaries"""
    summary: str = Field(..., description="Generated summary text")

# Agent Configuration Models
class AgentCreate(BaseModel):
    """Request model for creating new agent with configuration"""
    name: str = Field(..., description="Agent name")
    description: str = Field(..., description="Agent description")
    language: str = Field(default="en-IN", description="Language code")
    voice: str = Field(default="en-IN-Chirp3-HD-Sulafat", description="Voice model identifier")
    speed: float = Field(default=1.0, description="Speech speed multiplier")
    temperature: float = Field(default=0.0, ge=0.0, le=1.0, description="AI temperature (0-1)")
    basePrompt: str = Field(default="", description="AI agent base prompt")
    greeting: str = Field(default="", description="Initial greeting message")
    guardrails: str = Field(default="", description="Safety guidelines and boundaries")
    companyName: str = Field(default="", description="Company name")
    companyProfile: str = Field(default="", description="Company profile/description")
    viewerEnabled: bool = Field(default=False, description="Allow anonymous viewers to access this agent")

class AgentUpdate(BaseModel):
    """Request model for updating existing agent configuration"""
    name: Optional[str] = Field(None, description="Agent name")
    description: Optional[str] = Field(None, description="Agent description")
    language: Optional[str] = Field(None, description="Language code")
    voice: Optional[str] = Field(None, description="Voice model identifier")
    speed: Optional[float] = Field(None, ge=0.0, description="Speech speed multiplier")
    temperature: Optional[float] = Field(None, ge=0.0, le=1.0, description="AI temperature (0-1)")
    basePrompt: Optional[str] = Field(None, description="AI agent base prompt")
    greeting: Optional[str] = Field(None, description="Initial greeting message")
    guardrails: Optional[str] = Field(None, description="Safety guidelines and boundaries")
    companyName: Optional[str] = Field(None, description="Company name")
    companyProfile: Optional[str] = Field(None, description="Company profile/description")
    viewerEnabled: Optional[bool] = Field(None, description="Allow anonymous viewers to access this agent")

class AgentResponse(BaseModel):
    """Response model for agent data"""
    agentId: str = Field(..., description="Unique agent identifier")
    name: str = Field(..., description="Agent name")
    description: str = Field(..., description="Agent description")
    language: str = Field(..., description="Language code")
    voice: str = Field(..., description="Voice model identifier")
    speed: float = Field(..., description="Speech speed multiplier")
    temperature: float = Field(..., description="AI temperature")
    basePrompt: str = Field(..., description="AI agent base prompt")
    greeting: str = Field(..., description="Initial greeting message")
    guardrails: str = Field(..., description="Safety guidelines")
    companyName: str = Field(..., description="Company name")
    companyProfile: str = Field(..., description="Company profile")
    viewerEnabled: bool = Field(default=False, description="Allow anonymous viewers to access this agent")
    createdAt: str = Field(..., description="Creation timestamp")
    updatedAt: str = Field(..., description="Last update timestamp")

class AgentViewerResponse(BaseModel):
    """Response model for agent data for viewers - limited fields only"""
    agentId: str = Field(..., description="Unique agent identifier")
    name: str = Field(..., description="Agent name")
    description: str = Field(..., description="Agent description")
    basePrompt: str = Field(..., description="AI agent base prompt")
    greeting: str = Field(..., description="Initial greeting message")
    guardrails: str = Field(..., description="Safety guidelines")

# User Roles Models
class GoogleAuthRequest(BaseModel):
    """Request model for Google Sign-In authentication"""
    idToken: str = Field(..., description="Firebase ID token from Google Sign-In")

class UserCreate(BaseModel):
    """Request model for creating new user"""
    email: str = Field(..., description="User email address")
    name: Optional[str] = Field(None, description="User full name (generated from email if not provided)")
    role: str = Field(..., description="User role: developer, sales, user, or viewer")
    assignedAgents: Optional[List[str]] = Field(default=[], description="List of assigned agent IDs")

class UserUpdate(BaseModel):
    """Request model for updating user"""
    name: Optional[str] = Field(None, description="User full name")
    role: Optional[str] = Field(None, description="User role: developer, sales, user, or viewer")
    assignedAgents: Optional[List[str]] = Field(None, description="List of assigned agent IDs")

class UserResponse(BaseModel):
    """Response model for user data"""
    userId: Optional[str] = Field(None, description="Firebase UID (None if user hasn't authenticated yet)")
    email: str = Field(..., description="User email address")
    name: str = Field(..., description="User full name")
    role: str = Field(..., description="User role: developer, sales, user, or viewer")
    assignedAgents: List[str] = Field(default=[], description="List of assigned agent IDs")
    createdAt: str = Field(..., description="Creation timestamp")
    updatedAt: str = Field(..., description="Last update timestamp")

class AuthResponse(BaseModel):
    """Response model for authentication"""
    user: UserResponse = Field(..., description="User data")
    token: Optional[str] = Field(None, description="JWT token or custom token")

# Viewer Session Models
class ViewerSessionCreate(BaseModel):
    """Request model for creating viewer session"""
    source: Optional[str] = Field(None, description="Source of visitor: site, agent, campaign")
    agentId: Optional[str] = Field(None, description="Agent ID if accessed via deep link")
    utm_campaign: Optional[str] = Field(None, description="UTM campaign parameter")
    deviceInfo: Optional[Dict[str, Any]] = Field(None, description="Device information")
    geoInfo: Optional[Dict[str, Any]] = Field(None, description="Geographic information")

class ViewerSessionResponse(BaseModel):
    """Response model for viewer session"""
    sessionId: str = Field(..., description="Unique viewer session ID")
    token: str = Field(..., description="Viewer session token")
    expiresAt: str = Field(..., description="Session expiration timestamp (ISO format)")
    timeRemaining: int = Field(..., description="Time remaining in seconds")
    createdAt: str = Field(..., description="Session creation timestamp")

class ViewerSessionExtend(BaseModel):
    """Request model for extending viewer session"""
    minutes: int = Field(15, ge=15, le=30, description="Minutes to extend (15 or 30)")

class ViewerSessionInfo(BaseModel):
    """Response model for viewer session information"""
    sessionId: str  # Email if available, otherwise original sessionId
    userId: Optional[str] = None  # Firebase UID from deviceInfo if available
    name: Optional[str] = None  # User name from deviceInfo if available
    source: Optional[str]
    agentId: Optional[str]
    createdAt: str
    expiresAt: str
    timeRemaining: int
    extended: bool
    totalDuration: int
    status: str  # active, expired, extended

# Session Models (for acmevoice_agent_sessions collection)
class ConversationMessage(BaseModel):
    """Single message in conversation"""
    id: Optional[str] = None
    role: str = Field(..., description="Role: user or assistant")
    text: str = Field(..., description="Message content")
    turn: int = Field(..., description="Turn number in conversation")

class SessionResponse(BaseModel):
    """Response model for session data"""
    session_id: str = Field(..., description="Unique session identifier")
    room_name: str = Field(..., description="LiveKit room name")
    user_identity: str = Field(..., description="User identity from token")
    conversation: List[ConversationMessage] = Field(..., description="Conversation history")
    started_at: str = Field(..., description="Session start time (ISO format)")
    ended_at: str = Field(..., description="Session end time (ISO format)")
    duration_seconds: int = Field(..., description="Duration in seconds")
    duration_hms: str = Field(..., description="Duration in HH:MM:SS format")
    message_count: int = Field(..., description="Number of messages")
    timestamp: str = Field(..., description="Timestamp")
    agent_id: Optional[str] = Field(None, description="Agent ID")
    agent_name: Optional[str] = Field(None, description="Agent name")
    is_viewer: bool = Field(default=False, description="Whether user was a viewer")
    language_preference: Optional[str] = Field(None, description="Language used")
    user_email: Optional[str] = Field(None, description="User email")
    user_name: Optional[str] = Field(None, description="User name")

# Add after SessionResponse model (around line 300)

class AgentSessionSummary(BaseModel):
    """Summary of sessions for a specific agent"""
    agent_id: str = Field(..., description="Agent ID")
    agent_name: str = Field(..., description="Agent name")
    session_count: int = Field(..., description="Number of sessions")
    sessions: List[SessionResponse] = Field(..., description="List of sessions for this agent")

class UserSessionGroup(BaseModel):
    """User with their agent sessions grouped"""
    user_email: Optional[str] = Field(None, description="User email")
    user_name: Optional[str] = Field(None, description="User name")
    user_identity: str = Field(..., description="User identity")
    total_sessions: int = Field(..., description="Total sessions across all agents")
    agents: List[AgentSessionSummary] = Field(..., description="Agents used by this user with their sessions")

class GroupedSessionsResponse(BaseModel):
    """Response model for grouped sessions"""
    users: List[UserSessionGroup] = Field(..., description="Users with their grouped agent sessions")
    total_users: int = Field(..., description="Total number of users")
    total_sessions: int = Field(..., description="Total number of sessions")
    total_usage_minutes: Optional[int] = Field(None, description="Total usage in minutes (only for developers)")

# ============================================================================
#  HELPER FUNCTIONS
# ============================================================================

async def get_gemini_embedding(text: str) -> List[float]:
    """
    Generate 768-dimensional embedding using Gemini text-embedding-004 model
    
    Args:
        text: Input text to embed (concatenated title + description)
        
    Returns:
        List[float]: 768-dimensional embedding vector
        
    Technical Details:
        - Model: "models/text-embedding-004" (latest Gemini embedding model)
        - Dimensions: 768 (fixed size for this model)
        - Task type: "retrieval_document" (optimized for semantic search)
        - Used for: Converting text to vectors for Qdrant storage
    """
    try:
        # Create embedding model instance
        # task_type="retrieval_document" optimizes embeddings for search use cases
        result = genai.embed_content(
            model="models/text-embedding-004",
            content=text,
            task_type="retrieval_document"
        )
        
        # Extract the embedding array from response
        # Returns 768-dimensional float array
        embedding = result['embedding']
        
        return embedding
        
    except Exception as e:
        # Handle Gemini API errors (rate limits, invalid key, network issues)
        logger.error(f"Error generating Gemini embedding: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to generate embedding: {str(e)}"
        )

async def ensure_qdrant_collection(collection_name: str, description: str = ""):
    """
    Ensure Qdrant collection exists with HNSW configuration
    Creates collection if it doesn't exist, otherwise does nothing
    
    HNSW (Hierarchical Navigable Small World) Configuration:
        - m: 16 - Number of connections per node (higher = better recall, more memory)
        - ef_construct: 100 - Search quality during index construction (higher = better quality, slower build)
        - full_scan_threshold: 10000 - Point count below which brute force is used instead of HNSW
        
    Vector Configuration:
        - size: 768 - Must match Gemini embedding dimensions
        - distance: Cosine - Best for semantic similarity (normalized dot product)
    
    Args:
        collection_name: Name of the Qdrant collection
        description: Optional description for logging
    """
    try:
        # Get list of existing collections
        collections = qdrant_client.get_collections()
        collection_names = [col.name for col in collections.collections]
        
        # Check if our collection already exists
        if collection_name not in collection_names:
            logger.info(f"Creating Qdrant collection: {collection_name} {description}")
            
            # Create collection with HNSW indexing for fast similarity search
            qdrant_client.create_collection(
                collection_name=collection_name,
                vectors_config=VectorParams(
                    size=768,  # Gemini text-embedding-004 produces 768D vectors
                    distance=Distance.COSINE,  # Cosine similarity for semantic search
                    hnsw_config=HnswConfigDiff(
                        m=16,  # Balanced connectivity (4-48 typical range)
                        ef_construct=100,  # Build quality (64-512 typical range)
                        full_scan_threshold=10000  # Use HNSW when collection > 10k points
                    )
                )
            )
            logger.info(f"Qdrant collection '{collection_name}' created successfully with HNSW indexing")
        else:
            logger.info(f"Qdrant collection '{collection_name}' already exists")
            
    except Exception as e:
        logger.error(f"Error ensuring Qdrant collection '{collection_name}': {str(e)}")
        # Don't raise exception - allow app to continue, errors will surface on first use

async def ensure_qdrant_collections():
    """
    Ensure all Qdrant collections exist with HNSW configuration
    """
    await ensure_qdrant_collection(QDRANT_COLLECTION_DOCUMENTS, "(Knowledge Base)")
    await ensure_qdrant_collection(QDRANT_COLLECTION_PRODUCT_CATALOG, "(Product Catalog)")


## This code if for reference snippet for user settings collection for redis ===== if required we can use this code ===============
# async def ensure_user_settings_collection():
#     """
#     Ensure user_settings collection exists in MongoDB with proper indexing
#     This collection replaces Redis hash operations for user configuration storage
    
#     Collection Structure:
#         {
#             "userId": "user123",          # Primary key
#             "language": "en-US",          # Language preference
#             "voice": "voice-model-id",    # Voice model selection
#             "basePrompt": "...",          # AI agent system prompt
#             "greetingMessage": "...",     # Initial greeting text
#             "guardrails": "...",          # Safety guidelines
#             "createdAt": ISODate,         # First created timestamp
#             "updatedAt": ISODate          # Last modified timestamp
#         }
#     """
#     try:
#         # Access user_settings collection in main database
#         user_settings = main_db[MONGO_COLLECTION_USER_SETTINGS]
        
#         # Create unique index on userId for fast lookups and uniqueness constraint
#         # This prevents duplicate userId entries and speeds up queries
#         await user_settings.create_index("userId", unique=True)
#         logger.info("User settings collection initialized with userId index")
        
#     except Exception as e:
#         logger.error(f"Error ensuring user_settings collection: {str(e)}")

def sanitize_base_prompt_for_viewer(base_prompt: str, company_name: str = "", company_profile: str = "") -> str:
    """
    Sanitize basePrompt by removing company-specific information for viewers.
    
    Args:
        base_prompt: The original base prompt text
        company_name: Company name to remove from prompt
        company_profile: Company profile to remove from prompt
        
    Returns:
        Sanitized base prompt with company context removed
    """
    if not base_prompt:
        return ""
    
    sanitized = base_prompt
    
    # Remove company name references (case-insensitive)
    if company_name:
        # Remove exact matches and variations
        sanitized = sanitized.replace(company_name, "[Company Name]")
        sanitized = sanitized.replace(company_name.lower(), "[Company Name]")
        sanitized = sanitized.replace(company_name.upper(), "[Company Name]")
        sanitized = sanitized.replace(company_name.capitalize(), "[Company Name]")
    
    # Remove company profile content if it's embedded in the prompt
    if company_profile:
        # Remove the full company profile text
        sanitized = sanitized.replace(company_profile, "[Company Profile]")
        # Also try case variations
        sanitized = sanitized.replace(company_profile.lower(), "[Company Profile]")
        sanitized = sanitized.replace(company_profile.upper(), "[Company Profile]")
    
    # Remove common company context patterns
    # Remove sections that explicitly mention company information
    import re
    # Remove patterns like "Company: [name]" or "About [company]"
    patterns_to_remove = [
        r'Company\s*:\s*[^\n]+',
        r'About\s+[^\n]+\s+company[^\n]*',
        r'company\s+name\s*:\s*[^\n]+',
        r'company\s+profile\s*:\s*[^\n]+',
    ]
    
    for pattern in patterns_to_remove:
        sanitized = re.sub(pattern, '[Company Information]', sanitized, flags=re.IGNORECASE)
    
    return sanitized

async def ensure_agents_collection():
    """
    Ensure agents collection exists in MongoDB with proper indexing
    This collection stores agent configurations with all settings
    
    Collection Structure:
        {
            "agentId": "unique-id",         # Primary key
            "name": "Agent Name",
            "description": "Agent description",
            "language": "en-IN",            # Language preference
            "voice": "voice-model-id",      # Voice model selection
            "speed": 1.0,                   # Speech speed
            "temperature": 0.0,             # AI temperature
            "basePrompt": "...",            # AI agent system prompt
            "greeting": "...",               # Initial greeting text
            "guardrails": "...",             # Safety guidelines
            "companyName": "...",            # Company name
            "companyProfile": "...",        # Company profile
            "createdAt": ISODate,            # First created timestamp
            "updatedAt": ISODate             # Last modified timestamp
        }
    """
    try:
        # Access agents collection in main database
        agents = main_db[MONGO_COLLECTION_AGENTS]
        
        # Create unique index on agentId for fast lookups and uniqueness constraint
        # This prevents duplicate agentId entries and speeds up queries
        await agents.create_index("agentId", unique=True)
        logger.info("Agents collection initialized with agentId index")
        
    except Exception as e:
        logger.error(f"Error ensuring agents collection: {str(e)}")

async def ensure_users_collection():
    """
    Ensure users collection exists in firebase-roles database with proper indexing
    This collection stores user roles and assigned agents
    
    Collection Structure:
        {
            "userId": "firebase-uid" | null,  # Firebase UID (null for whitelisted users not yet authenticated)
            "email": "user@example.com",      # User email (unique)
            "name": "User Name",              # User full name
            "role": "developer|sales|user|viewer", # User role
            "assignedAgents": ["agentId1", "agentId2"], # Assigned agent IDs
            "createdAt": ISODate,             # First created timestamp
            "updatedAt": ISODate              # Last modified timestamp
        }
    
    Indexing:
        - email: Unique index (prevents duplicate emails)
        - userId: No unique constraint (allows multiple null values for whitelisted users)
    
    Workflow:
        1. Admin creates user (whitelist) → userId: null
        2. User authenticates with Google → userId gets Firebase UID
        3. Multiple whitelisted users can exist (no unique constraint on userId)
    """
    try:
        if roles_db is None:
            logger.warning("Roles database not initialized, skipping users collection setup")
            return
            
        # Access users collection in firebase-roles database
        users = roles_db["users"]
        
        # Drop any existing userId unique index (we don't need it anymore)
        # Email will be the unique constraint instead
        try:
            existing_indexes = await users.list_indexes().to_list(length=None)
            for idx in existing_indexes:
                idx_name = idx.get("name", "")
                idx_key = idx.get("key", {})
                
                # Check for userId unique index
                is_userid_unique_index = (
                    (idx_name == "userId_1" or "userId" in str(idx_name).lower() or (idx_key and "userId" in idx_key))
                    and idx.get("unique", False)
                )
                
                if is_userid_unique_index:
                    logger.info(f"Dropping userId unique index: {idx_name} (no longer needed)")
                    try:
                        await users.drop_index(idx_name)
                        logger.info(f"✓ Dropped {idx_name} index")
                    except Exception as drop_error:
                        logger.warning(f"Could not drop userId index: {drop_error}")
        except Exception as e:
            logger.warning(f"Error checking/dropping userId indexes: {e}")
        
        # Create unique index on email (this is our primary unique constraint)
        try:
            await users.create_index("email", unique=True)
            logger.info("✅ Created unique index on email")
        except Exception as e:
            error_msg = str(e).lower()
            if "already exists" in error_msg or "duplicate" in error_msg:
                logger.info("Email unique index already exists")
            else:
                logger.warning(f"Email index creation issue: {e}")
        
        logger.info("Users collection initialized with email unique index (userId has no unique constraint)")
        
    except Exception as e:
        logger.error(f"Error ensuring users collection: {str(e)}")

async def ensure_viewer_sessions_collection():
    """
    Ensure viewer_sessions collection exists in firebase-roles database with proper indexing
    This collection stores viewer session data with TTL
    
    Collection Structure (simplified):
        {
            "schemaVersion": 2,                 # Schema version marker
            "sessionId": "unique-session-id",  # Primary key
            "token": "hashed-token",            # Hashed session token
            "source": "site|agent|campaign",    # Source of visitor
            "agentId": "agent-id",              # Agent ID if accessed via deep link
            "utm_campaign": "campaign-name",    # UTM campaign parameter
            "deviceInfo": {...},                # Device information
            "geoInfo": {...},                   # Geographic information
            "createdAt": ISODate,               # Session creation timestamp
            "expiresAt": ISODate,               # Session expiration timestamp (TTL)
            "lastAccessedAt": ISODate,          # Last access timestamp
            "baseTtlMinutes": 30,               # Base TTL granted at creation
            "extensionCount": 0,                # Number of extensions granted
            "totalExtendedMinutes": 0,          # Total minutes added via extensions
            "lastExtendedAt": ISODate|null,     # Last extension timestamp
            "lastExtendedBy": "sales-id"|null   # Who extended the session last
        }

    Note:
    - status/timeRemaining/totalDuration are derived at read time from expiresAt + extension metadata.
    - Analytics/audit events are stored in a separate viewer_session_events collection.
    """
    try:
        if roles_db is None:
            logger.warning("Roles database not initialized, skipping viewer_sessions collection setup")
            return
            
        # Access viewer_sessions collection in firebase-roles database
        viewer_sessions = roles_db[MONGO_COLLECTION_VIEWER_SESSIONS]
        
        # Create unique index on sessionId
        await viewer_sessions.create_index("sessionId", unique=True)
        
        # Create index on token for fast lookups
        await viewer_sessions.create_index("token")
        
        # Create TTL index on expiresAt (automatically delete expired sessions after 1 day grace period)
        await viewer_sessions.create_index("expiresAt", expireAfterSeconds=86400)  # 24 hours after expiration
        
        # Create indexes for common lookups/filters
        await viewer_sessions.create_index("deviceInfo.email")
        await viewer_sessions.create_index("deviceInfo.firebase_uid")
        await viewer_sessions.create_index("agentId")
        await viewer_sessions.create_index("createdAt")
        await viewer_sessions.create_index("lastAccessedAt")
        
        logger.info("Viewer sessions collection initialized with indexes and TTL")
        
        # CRITICAL: Validate existing sessions have correct datetime types
        logger.info("Validating viewer sessions schema...")
        
        # Count sessions with old schema or wrong datetime types
        invalid_sessions = await viewer_sessions.count_documents({
            "$or": [
                {"schemaVersion": {"$ne": 2}},
                {"schemaVersion": {"$exists": False}},
                {"expiresAt": {"$not": {"$type": "date"}}},
                {"createdAt": {"$not": {"$type": "date"}}}
            ]
        })
        
        if invalid_sessions > 0:
            logger.warning(f"⚠️  Found {invalid_sessions} viewer sessions with invalid schema!")
            logger.warning(f"⚠️  Please run migration script: python migrate_viewer_sessions.py")
            logger.warning(f"⚠️  (Stop the server first before running migration)")
        else:
            # Count total sessions
            total_sessions = await viewer_sessions.count_documents({})
            logger.info(f"✓ All {total_sessions} viewer sessions have valid schema (v2)")
        
    except Exception as e:
        logger.error(f"Error ensuring viewer_sessions collection: {str(e)}")

async def ensure_viewer_session_events_collection():
    """
    Ensure viewer_session_events collection exists in firebase-roles database with proper indexing.
    This collection stores viewer session analytics/audit events (append-only).

    Collection Structure:
        {
            "sessionId": "unique-session-id",
            "type": "session_start|session_extended|agent_accessed|...",
            "at": ISODate,
            "actor": "sales-id"|null,
            "data": {...}
        }
    """
    try:
        if roles_db is None:
            logger.warning("Roles database not initialized, skipping viewer_session_events collection setup")
            return

        viewer_session_events = roles_db[MONGO_COLLECTION_VIEWER_SESSION_EVENTS]
        await viewer_session_events.create_index("sessionId")
        await viewer_session_events.create_index("at")
        await viewer_session_events.create_index("type")
        logger.info("Viewer session events collection initialized with indexes")

    except Exception as e:
        logger.error(f"Error ensuring viewer_session_events collection: {str(e)}")

async def ensure_agent_sessions_collection():
    """
    Ensure acmevoice_agent_sessions collection exists with proper indexing
    This collection stores agent conversation sessions
    
    Collection Structure:
        {
            "session_id": "unique-id",
            "room_name": "room-xxx",
            "user_identity": "user-xxx",
            "conversation": [...],          # Array of messages
            "started_at": ISODate,
            "ended_at": ISODate,
            "duration_seconds": 123,
            "duration_hms": "00:02:03",
            "message_count": 10,
            "timestamp": ISODate,
            "agent_id": "agent-xxx",
            "user_role": "user",
            "is_viewer": false,
            "language_preference": "english",
            "user_email": "user@example.com",
            "user_name": "User Name"
        }
    """
    try:
        # Access agent_sessions collection in main database
        agent_sessions = main_db[MONGO_COLLECTION]
        
        # Create unique index on session_id
        await agent_sessions.create_index("session_id", unique=True)
        
        # Create indexes for filtering and sorting
        await agent_sessions.create_index("agent_id")
        await agent_sessions.create_index("user_role")
        await agent_sessions.create_index("is_viewer")
        await agent_sessions.create_index("user_email")
        await agent_sessions.create_index("user_identity")
        await agent_sessions.create_index([("ended_at", -1)])  # Descending for newest first
        
        logger.info("Agent sessions collection initialized with indexes")
        
    except Exception as e:
        logger.error(f"Error ensuring agent_sessions collection: {str(e)}")

# ============================================================================
#  FASTAPI APP INITIALIZATION
# ============================================================================

# Create FastAPI application instance with metadata
app = FastAPI(
    title="Acmevoice Admin Panel API",
    description="Backend API for Acmevoice AI Admin Panel with Qdrant vector database and Gemini AI",
)

# Add CORS middleware to allow frontend access
# Configured to match original Express.js CORS settings (allow all origins)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allow all origins - adjust for production security
    allow_credentials=True,
    allow_methods=["*"],  # Allow all HTTP methods (GET, POST, PUT, DELETE, etc.)
    allow_headers=["*"],  # Allow all headers
)

@app.on_event("startup")
async def startup_event():
    """
    Initialize database connections and collections on application startup
    Runs once when the FastAPI server starts
    """
    global main_db_client, calllogs_db_client, roles_db_client, main_db, calllogs_db, roles_db
    
    logger.info("Starting up FastAPI application...")
    
    # Connect to main MongoDB database (generic data + user settings)
    # DB_NAME is already set at module level (either from env or extracted from URI)
    db_name = DB_NAME
    # Double-check by extracting from MONGO_URI if available
    if MONGO_URI:
        uri_parts = MONGO_URI.split('/')
        if len(uri_parts) > 3:
            extracted_db = uri_parts[-1].split('?')[0]
            if extracted_db:
                db_name = extracted_db
                # Ensure DB_NAME matches (for consistency)
                if DB_NAME != extracted_db:
                    logger.warning(f"Database name mismatch: DB_NAME={DB_NAME}, URI has {extracted_db}. Using {extracted_db}")
                    db_name = extracted_db
    
    logger.info(f"Connecting to main MongoDB: {MONGO_URI.split('@')[0]}@*** (database: {db_name})")
    main_db_client = AsyncIOMotorClient(MONGO_URI)
    main_db = main_db_client[db_name]
    logger.info(f"✅ Using database: {db_name} for agents collection: {MONGO_COLLECTION_AGENTS}")
    logger.info(f"✅ Database name must match generic_acmevoice AGENTS_DB_NAME: {db_name}")
    
    # Verify agents collection exists and count documents
    try:
        agents_collection = main_db[MONGO_COLLECTION_AGENTS]
        agent_count = await agents_collection.count_documents({})
        logger.info(f"✅ Agents collection '{MONGO_COLLECTION_AGENTS}' exists with {agent_count} agent(s)")
        if agent_count > 0:
            # List first few agents for verification
            sample_agents = await agents_collection.find({}, {"agentId": 1, "name": 1}).limit(5).to_list(length=5)
            logger.info(f"✅ Sample agents:")
            for agent in sample_agents:
                logger.info(f"   - agentId: {agent.get('agentId')}, name: {agent.get('name', 'N/A')}")
        else:
            logger.warning(f"⚠️  WARNING: Agents collection is empty! Agents must be created via POST /api/agents")
    except Exception as e:
        logger.error(f"❌ Error checking agents collection: {e}")
    
    # Connect to call logs MongoDB database (separate connection)
    # Only connect if MONGO_URI_CALLLOGS is provided
    # if MONGO_URI_CALLLOGS and MONGO_URI_CALLLOGS.strip():
    #     logger.info(f"Connecting to call logs MongoDB: {MONGO_URI_CALLLOGS.split('@')[0] if '@' in MONGO_URI_CALLLOGS else '***'}@***")
    #     try:
    #         calllogs_db_client = AsyncIOMotorClient(MONGO_URI_CALLLOGS)
    #         calllogs_db = calllogs_db_client["exotel_db"]
    #         logger.info("✅ Call logs database connection established")
    #     except Exception as e:
    #         logger.error(f"❌ Failed to connect to call logs database: {e}")
    #         calllogs_db_client = None
    #         calllogs_db = None
    # else:
    #     logger.warning("⚠️  MONGO_URI_CALLLOGS not set - call logs database will not be available")
    #     calllogs_db_client = None
    #     calllogs_db = None
    
    # Ensure all Qdrant collections exist with HNSW configuration
    await ensure_qdrant_collections()
    
    # Ensure user_settings collection exists with userId index ====== used of Redis hash operations =============== can be used if required commented out func ln 365=======
    # await ensure_user_settings_collection()
    
    # Ensure agents collection exists with agentId index
    await ensure_agents_collection()

    await ensure_agent_sessions_collection()
    
    # Connect to firebase-roles database for user management
    try:
        # Use same connection string but different database name
        roles_db_client = AsyncIOMotorClient(MONGO_URI)
        roles_db = roles_db_client["firebase-roles"]
        logger.info("✅ Connected to firebase-roles database")
        await ensure_users_collection()
        await ensure_viewer_sessions_collection()
        await ensure_viewer_session_events_collection()
    except Exception as e:
        logger.error(f"❌ Failed to connect to firebase-roles database: {e}")
        roles_db = None
    
    logger.info("Startup complete - all connections established")

@app.get("/")
async def root():
    """Root endpoint - health check"""
    # Get database info for diagnostics
    db_info = {}
    try:
        agents_collection = main_db[MONGO_COLLECTION_AGENTS]
        agent_count = await agents_collection.count_documents({})
        db_info = {
            "database": MONGO_URI.split('/')[-1].split('?')[0] if MONGO_URI else "unknown",
            "agents_collection": MONGO_COLLECTION_AGENTS,
            "total_agents": agent_count
        }
    except Exception as e:
        db_info = {"error": str(e)}
    
    return {
        "status": "healthy",
        "service": "acmevoice_generic_backend",
        "version": "2.0.0",
        "database_info": db_info,
        "message": "Acmevoice Admin Panel API is running",
        "endpoints": {
            "agents": "/api/agents",
            "docs": "/docs",
            "health": "/"
        }
    }

@app.get("/api/health")
async def health_check():
    """Health check endpoint"""
    try:
        # Check MongoDB connection
        if main_db is None:
            return {"status": "error", "message": "MongoDB not connected"}
        
        # Check Qdrant connection
        try:
            qdrant_client.get_collections()
        except:
            return {"status": "error", "message": "Qdrant not connected"}
        
        return {
            "status": "healthy",
            "mongodb": "connected",
            "qdrant": "connected",
            "timestamp": datetime.utcnow().isoformat()
        }
    except Exception as e:
        return {"status": "error", "message": str(e)}

@app.on_event("shutdown")
async def shutdown_event():
    """
    Close database connections on application shutdown
    Ensures clean shutdown and resource cleanup
    """
    logger.info("Shutting down FastAPI application...")
    
    # Close MongoDB connections
    if main_db_client:
        main_db_client.close()
        logger.info("Main MongoDB connection closed")
    
    # if calllogs_db_client:
    #     calllogs_db_client.close()
    #     logger.info("Call logs MongoDB connection closed")
    
    logger.info("Shutdown complete")

# ============================================================================
#  AUTHENTICATION & AUTHORIZATION DEPENDENCIES
# ============================================================================
# def _parse_mongo_datetime(value: Any) -> Optional[datetime]:
#     """
#     Parse MongoDB datetime value to naive UTC datetime object.
#     CRITICAL: Always returns naive datetime (no timezone) to match datetime.utcnow()
    
#     Handles:
#     - datetime objects (both naive and timezone-aware)
#     - ISO string formats (with or without 'Z' suffix)
#     - Invalid/None values (returns None)
#     """
#     if value is None:
#         return None
    
#     # Handle datetime objects
#     if isinstance(value, datetime):
#         # If timezone-aware, convert to UTC and make naive
#         if value.tzinfo is not None:
#             # Convert to UTC first, then remove timezone
#             utc_time = value.astimezone(timezone.utc)
#             return utc_time.replace(tzinfo=None)
#         # Already naive, return as-is
#         return value
    
#     # Handle string values
#     if isinstance(value, str) and value:
#         try:
#             # Remove 'Z' suffix if present
#             clean_value = value.replace('Z', '').replace('+00:00', '')
            
#             # Parse ISO format
#             parsed = datetime.fromisoformat(clean_value)
            
#             # Make naive if timezone-aware
#             if parsed.tzinfo is not None:
#                 utc_time = parsed.astimezone(timezone.utc)
#                 return utc_time.replace(tzinfo=None)
            
#             return parsed
#         except Exception as e:
#             logger.error(f"Failed to parse datetime string '{value}': {e}")
#             return None
    
#     logger.error(f"Invalid datetime value type: {type(value)}, value: {value}")
#     return None

def _parse_mongo_datetime(value: Any) -> Optional[datetime]:  
    if value is None:  
        return None  
    if isinstance(value, datetime):  
        if value.tzinfo is not None:  
            return value.astimezone(timezone.utc).replace(tzinfo=None)  
        return value  
    if isinstance(value, str) and value.strip():  
        try:  
            clean = value.strip().removesuffix('Z').removesuffix('+00:00')  
            parsed = datetime.fromisoformat(clean)  
            if parsed.tzinfo is not None:  
                return parsed.astimezone(timezone.utc).replace(tzinfo=None)  
            return parsed  
        except Exception as e:  
            logger.error(f"Failed to parse datetime '{value}': {e}")  
            return None  
    return None  

def _viewer_session_base_minutes(session: Dict[str, Any]) -> int:
    base = session.get("baseTtlMinutes")
    if isinstance(base, int) and base > 0:
        return base
    return VIEWER_SESSION_TTL_MINUTES

def normalize_user_role(role: Optional[str]) -> str:
    lower = (role or "").strip().lower()
    if lower in ("visitor/viewer", "viewer/visitor"):
        return "viewer"
    if lower == "visitor":
        return "viewer"
    return lower

def _viewer_session_total_extended_minutes(session: Dict[str, Any]) -> int:
    total = session.get("totalExtendedMinutes")
    if isinstance(total, int) and total >= 0:
        return total

    extensions = session.get("extensions")
    if isinstance(extensions, list):
        minutes_total = 0
        for ext in extensions:
            if not isinstance(ext, dict):
                continue
            minutes = ext.get("minutes")
            if isinstance(minutes, int) and minutes > 0:
                minutes_total += minutes
        return minutes_total

    total_duration = session.get("totalDuration")
    if isinstance(total_duration, (int, float)) and total_duration > 0:
        base_minutes = _viewer_session_base_minutes(session)
        derived = int(total_duration // 60) - base_minutes
        return max(0, derived)

    return 0

def _viewer_session_is_extended(session: Dict[str, Any]) -> bool:
    if session.get("extended") is True:
        return True
    return _viewer_session_total_extended_minutes(session) > 0


def _viewer_session_status(session: Dict[str, Any], now: datetime) -> str:
    """
    Determine session status: expired, extended, or active
    CRITICAL: This function determines the session state shown to users
    
    Args:
        session: Session document from MongoDB
        now: Current UTC time (MUST be naive datetime)
    
    Returns:
        str: "expired", "extended", or "active"
    """
    expires_at = _parse_mongo_datetime(session.get("expiresAt"))
    session_id = session.get("sessionId", "unknown")
    
    # Validate expires_at exists and is valid
    if not expires_at:
        logger.error(f"❌ Session {session_id} has NO VALID expiresAt - marking as expired")
        return "expired"
    
    # Ensure 'now' is naive (no timezone)
    if now.tzinfo is not None:
        logger.warning(f"⚠️  'now' parameter has timezone info - converting to naive UTC")
        now = now.replace(tzinfo=None)
    
    # Calculate time difference
    time_diff_seconds = (expires_at - now).total_seconds()
    
    # Check if expired (with detailed logging)
    is_expired = time_diff_seconds <= 0
    
    if is_expired:
        logger.info(f"❌ EXPIRED: Session {session_id} expired {abs(time_diff_seconds)}s ago "
                   f"(expiresAt: {expires_at.isoformat()}, now: {now.isoformat()})")
        return "expired"
    
    # Check if extended
    is_extended = _viewer_session_is_extended(session)
    
    if is_extended:
        logger.info(f"✅ EXTENDED: Session {session_id} is active and extended, "
                   f"{time_diff_seconds}s remaining (expiresAt: {expires_at.isoformat()})")
        return "extended"
    
    logger.info(f"✅ ACTIVE: Session {session_id} is active, "
               f"{time_diff_seconds}s remaining (expiresAt: {expires_at.isoformat()})")
    return "active"

def _viewer_session_total_duration_seconds(session: Dict[str, Any]) -> int:
    created_at = _parse_mongo_datetime(session.get("createdAt"))
    expires_at = _parse_mongo_datetime(session.get("expiresAt"))
    if created_at and expires_at:
        return max(0, int((expires_at - created_at).total_seconds()))

    base_minutes = _viewer_session_base_minutes(session)
    total_extended_minutes = _viewer_session_total_extended_minutes(session)
    return int((base_minutes + total_extended_minutes) * 60)

async def record_viewer_session_event(
    session_id: str,
    event_type: str,
    data: Optional[Dict[str, Any]] = None,
    actor: Optional[str] = None,
):
    if not session_id or roles_db is None:
        return

    try:
        events_collection = roles_db[MONGO_COLLECTION_VIEWER_SESSION_EVENTS]
        doc: Dict[str, Any] = {
            "sessionId": session_id,
            "type": event_type,
            "at": datetime.utcnow(),
        }
        if data:
            doc["data"] = data
        if actor:
            doc["actor"] = actor
        await events_collection.insert_one(doc)
    except Exception as e:
        # Do not fail core flows if analytics insert fails
        logger.warning(f"Failed to record viewer session event ({event_type}) for {session_id}: {e}")

async def validate_viewer_token(token: str) -> Optional[Dict[str, Any]]:
    """
    Validate viewer session token and return session data
    
    CRITICAL FIXES:
    1. Better datetime handling
    2. Detailed expiry checking with logging
    3. Proper error handling
    
    Args:
        token: Plain viewer session token
        
    Returns:
        dict: Session document if valid, None if invalid/expired
    """
    if roles_db is None:
        logger.warning("❌ Roles database not initialized")
        return None
    
    try:
        viewer_sessions = roles_db[MONGO_COLLECTION_VIEWER_SESSIONS]
        token_hash = hash_viewer_token(token)
        
        logger.debug(f"🔍 Looking up viewer session with token hash: {token_hash[:16]}...")
        
        # Find session by token hash
        session = await viewer_sessions.find_one({"token": token_hash})
        
        if not session:
            logger.warning("❌ Viewer session not found with provided token")
            return None
        
        session_id = session.get('sessionId')
        logger.info(f"✅ Found viewer session: {session_id}")
        
        # Parse expiration time (CRITICAL: must be naive UTC)
        now = datetime.utcnow()  # Always naive UTC
        expires_at = _parse_mongo_datetime(session.get("expiresAt"))
        
        if not expires_at:
            logger.error(f"❌ Session {session_id} has INVALID expiresAt: {session.get('expiresAt')}")
            return None
        
        # Calculate time remaining
        time_remaining_seconds = (expires_at - now).total_seconds()
        
        # Check if expired
        if time_remaining_seconds <= 0:
            logger.warning(f"❌ Session {session_id} EXPIRED {abs(time_remaining_seconds)}s ago "
                          f"(expired at: {expires_at.isoformat()}, now: {now.isoformat()})")
            return None
        
        logger.info(f"✅ Session {session_id} is VALID - {time_remaining_seconds}s remaining "
                   f"(expires at: {expires_at.isoformat()})")
        
        # Update last accessed time (for analytics)
        await viewer_sessions.update_one(
            {"sessionId": session_id},
            {"$set": {"lastAccessedAt": now}}
        )
        
        # Remove MongoDB _id
        if "_id" in session:
            del session["_id"]
        
        # Convert datetime fields to ISO strings for response
        for field in ["createdAt", "expiresAt", "lastAccessedAt"]:
            if field in session and isinstance(session[field], datetime):
                session[field] = session[field].isoformat()
        
        return session
        
    except Exception as e:
        logger.error(f"❌ Error validating viewer token: {str(e)}", exc_info=True)
        return None

async def get_current_user(authorization: Optional[str] = Header(None)):
    """
    Dependency to get current authenticated user from Firebase token or viewer session token
    
    Supports two authentication methods:
    1. Firebase ID token (for authenticated users: developer, sales, user)
    2. Viewer session token (for anonymous viewers)
    
    Args:
        authorization: Bearer token from Authorization header
        
    Returns:
        dict: User document from MongoDB with role and assignedAgents, or viewer session data
    """
    if not authorization:
        raise HTTPException(
            status_code=401, 
            detail="Authorization header missing"
        )
    
    try:
        # Extract token from "Bearer <token>"
        token = authorization.replace("Bearer ", "").strip()
        if not token:
            raise HTTPException(
                status_code=401, 
                detail="Token missing"
            )
        
        # Try viewer token first (shorter tokens, URL-safe format)
        # Viewer tokens are typically 32-byte URL-safe strings (43 chars with padding)
        # Firebase JWT tokens are much longer (typically 800+ characters)
        
        is_likely_viewer_token = len(token) < 200
        
        if is_likely_viewer_token:
            logger.info(f"Attempting viewer token validation (length: {len(token)})")
            try:
                viewer_session = await validate_viewer_token(token)
                if viewer_session:
                    logger.info(f"Viewer session validated: {viewer_session.get('sessionId')}")
                    # Return viewer session as user-like object
                    return {
                        "userId": viewer_session["sessionId"],
                        "email": f"viewer-{viewer_session['sessionId']}@anonymous",
                        "name": "Viewer",
                        "role": "viewer",
                        "assignedAgents": [],
                        "sessionData": viewer_session,
                        "isViewer": True
                    }
                else:
                    logger.warning("Viewer token validation returned None - token may be invalid or expired")
                    # If it's clearly a viewer token but validation failed, don't try Firebase
                    raise HTTPException(
                        status_code=401,
                        detail="Invalid or expired viewer session token. Please log in again."
                    )
            except HTTPException:
                # Re-raise HTTP exceptions (like the one above)
                raise
            except Exception as e:
                logger.warning(f"Viewer token validation failed: {str(e)}")
                # If it's clearly a viewer token but validation failed, don't try Firebase
                if is_likely_viewer_token:
                    raise HTTPException(
                        status_code=401,
                        detail=f"Invalid viewer session token: {str(e)}"
                    )
                # Otherwise, continue to try Firebase token
        
        # If not a viewer token, try Firebase token
        logger.info(f"Attempting Firebase token validation (length: {len(token)})")
        try:
            decoded_token = verify_id_token(token)
            user_id = decoded_token.get("uid")
            email = decoded_token.get("email", "")
            name = decoded_token.get("name", email.split("@")[0] if email else "Viewer")
            
            if not user_id:
                raise HTTPException(
                    status_code=401, 
                    detail="Invalid Firebase token: no UID"
                )
            
            # Get user from MongoDB
            if roles_db is None:
                raise HTTPException(
                    status_code=500, 
                    detail="Roles database not initialized"
                )
            
            users = roles_db["users"]
            user = await users.find_one({"userId": user_id})
            
            if not user:
                # Check if this is a viewer user (non-whitelisted user with Firebase auth)
                # Look up viewer session by Firebase UID in deviceInfo
                viewer_sessions = roles_db[MONGO_COLLECTION_VIEWER_SESSIONS]
                
                now = datetime.utcnow()

                # Prefer a valid (unexpired) session regardless of stored status
                viewer_session = await viewer_sessions.find_one(
                    {
                        "$or": [
                            {"deviceInfo.firebase_uid": user_id},
                            {"deviceInfo.email": email}
                        ],
                        "expiresAt": {"$gt": now}
                    },
                    sort=[("expiresAt", -1), ("createdAt", -1)]
                )

                # Fallback: fetch most recent session (may be expired or legacy format)
                if not viewer_session:
                    viewer_session = await viewer_sessions.find_one(
                        {
                            "$or": [
                                {"deviceInfo.firebase_uid": user_id},
                                {"deviceInfo.email": email}
                            ]
                        },
                        sort=[("createdAt", -1)]
                    )
                
                if viewer_session:
                    # This is a viewer user authenticated via Google
                    # Check if session is still valid
                    expires_at = _parse_mongo_datetime(viewer_session.get("expiresAt"))
                    if not expires_at or now >= expires_at:
                        logger.warning(f"Viewer session expired for Firebase UID: {user_id}")
                        raise HTTPException(
                            status_code=401,
                            detail="Your viewer session has expired. Please log in again."
                        )

                    # Ensure deviceInfo has Firebase UID/email/name for future lookups and migrate to simplified schema
                    updates: Dict[str, Any] = {"lastAccessedAt": now, "schemaVersion": 2}
                    device_info = viewer_session.get("deviceInfo") or {}

                    if user_id and device_info.get("firebase_uid") != user_id:
                        updates["deviceInfo.firebase_uid"] = user_id
                        device_info["firebase_uid"] = user_id
                    if email and not device_info.get("email"):
                        updates["deviceInfo.email"] = email
                        device_info["email"] = email
                    if name and not device_info.get("name"):
                        updates["deviceInfo.name"] = name
                        device_info["name"] = name

                    base_minutes = _viewer_session_base_minutes(viewer_session)
                    total_extended_minutes = _viewer_session_total_extended_minutes(viewer_session)
                    extension_count = viewer_session.get("extensionCount")
                    if not isinstance(extension_count, int) or extension_count < 0:
                        extensions_raw = viewer_session.get("extensions")
                        if isinstance(extensions_raw, list):
                            extension_count = len([e for e in extensions_raw if isinstance(e, dict)])
                        else:
                            extension_count = 1 if total_extended_minutes > 0 else 0

                    last_extended_at = _parse_mongo_datetime(viewer_session.get("lastExtendedAt"))
                    last_extended_by = viewer_session.get("lastExtendedBy") if isinstance(viewer_session.get("lastExtendedBy"), str) else None
                    extensions = viewer_session.get("extensions")
                    if not last_extended_at and isinstance(extensions, list) and extensions:
                        last_ext = extensions[-1] if isinstance(extensions[-1], dict) else None
                        if last_ext:
                            last_extended_at = _parse_mongo_datetime(last_ext.get("extendedAt"))
                            if not last_extended_by and isinstance(last_ext.get("extendedBy"), str):
                                last_extended_by = last_ext.get("extendedBy")

                    updates.update({
                        "baseTtlMinutes": base_minutes,
                        "extensionCount": extension_count,
                        "totalExtendedMinutes": total_extended_minutes,
                        "lastExtendedAt": last_extended_at,
                        "lastExtendedBy": last_extended_by,
                    })

                    await viewer_sessions.update_one(
                        {"sessionId": viewer_session.get("sessionId")},
                        {
                            "$set": updates,
                            "$unset": {
                                "extensions": "",
                                "events": "",
                                "contentAccessed": "",
                                "status": "",
                                "extended": "",
                                "totalDuration": "",
                            },
                        }
                    )
                    viewer_session["deviceInfo"] = device_info
                    if "_id" in viewer_session:
                        del viewer_session["_id"]
                        
                    # Session is valid - return viewer user
                    email_from_session = viewer_session.get("deviceInfo", {}).get("email", "")
                    name_from_session = viewer_session.get("deviceInfo", {}).get("name", "Viewer")
                    
                    return {
                        "userId": viewer_session["sessionId"],
                        "email": email_from_session or email or f"viewer-{viewer_session['sessionId']}@anonymous",
                        "name": name_from_session or name,
                        "role": "viewer",
                        "assignedAgents": [],
                        "sessionData": viewer_session,
                        "isViewer": True
                    }
                
                # User not found in database - they must authenticate through /api/roles/auth/google first
                raise HTTPException(
                    status_code=403,
                    detail="User not found. Please authenticate through the authentication endpoint."
                )
            
            # Remove MongoDB _id
            if "_id" in user:
                del user["_id"]
            
            # Convert datetime to ISO string
            if "createdAt" in user and isinstance(user["createdAt"], datetime):
                user["createdAt"] = user["createdAt"].isoformat()
            if "updatedAt" in user and isinstance(user["updatedAt"], datetime):
                user["updatedAt"] = user["updatedAt"].isoformat()

            user["role"] = normalize_user_role(user.get("role"))
            user["isViewer"] = False
            logger.info(f"Firebase user authenticated: {user.get('email')}")
            return user
            
        except HTTPException:
            raise
        except Exception as e:
            logger.error(f"Firebase token validation failed: {str(e)}")
            # Check if error is about token format (JWT parsing)
            error_msg = str(e)
            if "Wrong number of segments" in error_msg or "Invalid token" in error_msg:
                # This might be a viewer token that wasn't caught earlier
                if is_likely_viewer_token:
                    raise HTTPException(
                        status_code=401,
                        detail="Invalid viewer session token. Please log in again."
                    )
            raise HTTPException(
                status_code=401, 
                detail=f"Invalid authentication token: {str(e)}"
            )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Authentication error: {str(e)}")
        raise HTTPException(
            status_code=401, 
            detail="Authentication failed"
        )

def require_role(allowed_roles: List[str]):
    """
    Decorator factory for role-based access control
    
    Args:
        allowed_roles: List of roles that can access the endpoint (e.g., ["developer", "sales", "viewer"])
        
    Returns:
        Dependency function that checks user role
    """
    async def role_checker(current_user: dict = Depends(get_current_user)):
        user_role = current_user.get("role", "user")
        if user_role not in allowed_roles:
            raise HTTPException(
                status_code=403,
                detail=f"Access denied. Required roles: {', '.join(allowed_roles)}"
            )
        return current_user
    return role_checker

# ============================================================================
#  QDRANT KNOWLEDGE BASE ENDPOINTS (7 endpoints)
# ============================================================================

@app.post("/api/qdrant/documents")
async def upsert_document(doc: DocumentCreate, current_user: dict = Depends(get_current_user)):
    """
    Add new document to knowledge base with Gemini embedding
    
    Process Flow:
        1. Concatenate title and description for embedding
        2. Generate 768D vector using Gemini text-embedding-004
        3. Create unique point ID using current timestamp
        4. Store in Qdrant with HNSW indexing for fast retrieval
        
    Args:
        doc: DocumentCreate with title and description
        
    Returns:
        dict: Success message with assigned document ID
        
    Technical Details:
        - ID Generation: Unix timestamp (milliseconds) ensures uniqueness
        - Embedding: Gemini text-embedding-004 (768 dimensions)
        - Storage: Qdrant vector database with payload metadata
        - Indexing: HNSW for O(log n) similarity search
    
    Security:
        - Viewers are not allowed to access knowledge base
    """
    try:
        # Block viewers from accessing knowledge base
        user_role = current_user.get("role", "user")
        if user_role == "viewer":
            raise HTTPException(
                status_code=403,
                detail="Access denied. Viewers cannot access knowledge base."
            )
        # Validate input fields
        if not doc.title or not doc.description:
            raise HTTPException(
                status_code=400,
                detail="Both title and description are required"
            )
        
        # Concatenate title and description for embedding
        # Format: "Title\n\nDescription" maintains semantic structure
        text = f"{doc.title}\n\n{doc.description}"
        
        # Generate 768-dimensional embedding using Gemini
        vector = await get_gemini_embedding(text)
        
        # Create unique ID using current timestamp in milliseconds
        # This matches the Express.js implementation (Date.now())
        point_id = int(datetime.now().timestamp() * 1000)
        
        # Create point structure for Qdrant insertion
        # Point includes: ID, vector (768D), and payload (metadata)
        # agentId is now required and always stored
        payload = {
            "title": doc.title,
            "description": doc.description,
            "agentId": doc.agentId  # Required field, always stored
        }
        
        point = PointStruct(
            id=point_id,
            vector=vector,
            payload=payload
        )
        
        # Insert into Qdrant collection
        # HNSW index automatically updates for fast similarity search
        qdrant_client.upsert(
            collection_name=QDRANT_COLLECTION,
            points=[point]
        )
        
        return {
            "message": "Saved to Qdrant",
            "id": point_id
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error upserting document: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to save to Qdrant: {str(e)}"
        )

@app.get("/api/qdrant/documents")
async def list_documents(
    limit: int = Query(default=20, ge=1, le=100, description="Number of documents to return"),
    offset: Optional[str] = Query(default=None, description="Pagination offset"),
    agentId: Optional[str] = Query(default=None, description="Filter by agent ID"),
    current_user: dict = Depends(get_current_user)
):
    """
    List documents from knowledge base with pagination
    
    Uses Qdrant scroll API for efficient pagination through large collections
    
    Args:
        limit: Maximum number of documents to return (default 20, max 100)
        offset: Pagination offset from previous response (optional)
        
    Returns:
        dict: Contains points array and next_page_offset for pagination
        
    Pagination:
        - First request: Don't provide offset
        - Subsequent requests: Use next_page_offset from previous response
        - End of data: next_page_offset will be None/null
    
    Security:
        - Viewers are not allowed to access knowledge base
    """
    try:
        # Block viewers from accessing knowledge base
        user_role = current_user.get("role", "user")
        if user_role == "viewer":
            raise HTTPException(
                status_code=403,
                detail="Access denied. Viewers cannot access knowledge base."
            )
        # Build filter if agentId is provided
        # Note: scroll method uses scroll_filter, not query_filter
        scroll_filter = None
        if agentId:
            scroll_filter = Filter(
                must=[
                    FieldCondition(
                        key="agentId",
                        match=MatchValue(value=agentId)
                    )
                ]
            )
        
        # Execute scroll query on Qdrant collection
        # Scroll is optimized for sequential pagination
        # with_payload=True: Include document metadata (title, description)
        # with_vectors=False: Exclude 768D vectors (saves bandwidth)
        result = qdrant_client.scroll(
            collection_name=QDRANT_COLLECTION,
            scroll_filter=scroll_filter,
            limit=limit,
            offset=offset if offset else None,
            with_payload=True,
            with_vectors=False
        )
        
        # No need for client-side filtering - backend filter already applied via scroll_filter
        points = result[0]
        
        # Return tuple: (points, next_offset)
        # Convert to dict format matching Express.js response
        return {
            "points": [
                {
                    "id": point.id,
                    "payload": point.payload
                }
                for point in points
            ],
            "next_page_offset": result[1]  # Use for next pagination request
        }
        
    except Exception as e:
        logger.error(f"Error listing documents: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to list documents: {str(e)}"
        )

@app.get("/api/qdrant/documents/all")
async def fetch_all_documents(
    agentId: Optional[str] = Query(default=None, description="Filter by agent ID"),
    current_user: dict = Depends(get_current_user)
):
    """
    Fetch ALL documents from knowledge base (no pagination limit)
    
    Used by frontend to display complete knowledge base in one request
    Loops through all pages automatically using scroll API
    
    Warning: For large collections (>10k documents), this may be slow
    Consider using paginated endpoint for better performance
    
    Args:
        agentId: Optional agent ID to filter documents
    
    Returns:
        dict: Contains all points in collection
    
    Security:
        - Viewers are not allowed to access knowledge base
    """
    try:
        # Block viewers from accessing knowledge base
        user_role = current_user.get("role", "user")
        if user_role == "viewer":
            raise HTTPException(
                status_code=403,
                detail="Access denied. Viewers cannot access knowledge base."
            )
        all_points = []
        offset = None
        has_more = True
        
        # Build filter if agentId is provided
        # Note: scroll method uses scroll_filter, not query_filter
        scroll_filter = None
        if agentId:
            scroll_filter = Filter(
                must=[
                    FieldCondition(
                        key="agentId",
                        match=MatchValue(value=agentId)
                    )
                ]
            )
        
        # Loop through all pages until no more data
        while has_more:
            # Fetch batch of 100 documents per iteration
            result = qdrant_client.scroll(
                collection_name=QDRANT_COLLECTION,
                scroll_filter=scroll_filter,
                limit=100,
                offset=offset,
                with_payload=True,
                with_vectors=False
            )
            
            # result is tuple: (points, next_offset)
            points_batch = result[0]
            next_offset = result[1]
            
            # No need for client-side filtering - backend filter already applied
            # Add points to accumulator
            all_points.extend(points_batch)
            
            # Check if more pages exist
            if next_offset is None:
                has_more = False
            else:
                offset = next_offset
        
        # Convert points to dict format matching Express.js response
        return {
            "points": [
                {
                    "id": point.id,
                    "payload": point.payload
                }
                for point in all_points
            ]
        }
        
    except Exception as e:
        logger.error(f"Error fetching all documents: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to fetch all documents: {str(e)}"
        )

@app.get("/api/qdrant/documents/{id}")
async def get_document_by_id(id: str, current_user: dict = Depends(get_current_user)):
    """
    Retrieve single document by ID
    
    Args:
        id: Document ID (can be string or numeric)
        
    Returns:
        dict: Document with id and payload (title, description)
        
    Error Handling:
        - Returns 404 if document not found
        - Handles both string and numeric IDs
    
    Security:
        - Viewers are not allowed to access knowledge base
    """
    try:
        # Block viewers from accessing knowledge base
        user_role = current_user.get("role", "user")
        if user_role == "viewer":
            raise HTTPException(
                status_code=403,
                detail="Access denied. Viewers cannot access knowledge base."
            )
        # Convert ID to appropriate type (int if numeric, else string)
        try:
            point_id = int(id)
        except ValueError:
            point_id = id
        
        # Retrieve specific points by ID from Qdrant
        result = qdrant_client.retrieve(
            collection_name=QDRANT_COLLECTION,
            ids=[point_id],
            with_payload=True,
            with_vectors=False
        )
        
        # Check if document was found
        if not result or len(result) == 0:
            raise HTTPException(
                status_code=404,
                detail="Document not found"
            )
        
        # Return first (and only) result
        point = result[0]
        return {
            "id": point.id,
            "payload": point.payload
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error retrieving document: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to retrieve document: {str(e)}"
        )

@app.put("/api/qdrant/documents/{id}")
async def edit_document(id: str, doc: DocumentUpdate, current_user: dict = Depends(get_current_user)):
    """
    Update existing document with new content
    
    Important: Regenerates embedding since content changed
    Validates agentId ownership before updating
    Uses upsert operation to completely replace existing document
    
    Args:
        id: Document ID to update
        doc: DocumentUpdate with new title, description, and agentId (required for ownership validation)
        
    Returns:
        dict: Success message with document ID
        
    Technical Details:
        - Validates document belongs to specified agentId
        - Regenerates 768D embedding for new content
        - Upsert replaces entire point (vector + payload)
        - HNSW index automatically updates
        - Same ID ensures old document is replaced
        
    Security:
        - Returns 403 if agentId doesn't match document owner
        - Prevents unauthorized updates
        - Viewers are not allowed to access knowledge base
    """
    try:
        # Block viewers from accessing knowledge base
        user_role = current_user.get("role", "user")
        if user_role == "viewer":
            raise HTTPException(
                status_code=403,
                detail="Access denied. Viewers cannot access knowledge base."
            )
        # Validate required fields
        if not doc.title or not doc.description:
            raise HTTPException(
                status_code=400,
                detail="Both title and description are required"
            )
        
        # Validate agentId is provided for ownership verification
        if not doc.agentId:
            raise HTTPException(
                status_code=400,
                detail="agentId is required for ownership validation"
            )
        
        # Convert ID to appropriate type
        try:
            point_id = int(id)
        except ValueError:
            point_id = id
        
        # First, retrieve existing document to verify ownership
        existing_result = qdrant_client.retrieve(
            collection_name=QDRANT_COLLECTION,
            ids=[point_id],
            with_payload=True,
            with_vectors=False
        )
        
        # Check if document exists
        if not existing_result or len(existing_result) == 0:
            raise HTTPException(
                status_code=404,
                detail="Document not found"
            )
        
        # Verify ownership - check if agentId matches
        existing_payload = existing_result[0].payload
        existing_agent_id = existing_payload.get("agentId")
        
        if existing_agent_id != doc.agentId:
            raise HTTPException(
                status_code=403,
                detail=f"Document does not belong to agent {doc.agentId}. Document belongs to agent {existing_agent_id}"
            )
        
        # Concatenate new content for embedding
        text = f"{doc.title}\n\n{doc.description}"
        
        # Regenerate embedding for updated content
        # Important: Vector must be recalculated when text changes
        vector = await get_gemini_embedding(text)
        
        # Create point with same ID (will replace existing)
        # Preserve agentId from existing document to ensure consistency
        payload = {
            "title": doc.title,
            "description": doc.description,
            "agentId": doc.agentId  # Use provided agentId (already validated)
        }
        
        point = PointStruct(
            id=point_id,
            vector=vector,
            payload=payload
        )
        
        # Upsert replaces the existing point atomically
        qdrant_client.upsert(
            collection_name=QDRANT_COLLECTION,
            points=[point]
        )
        
        return {
            "message": "Document updated",
            "id": point_id
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error updating document: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to update document: {str(e)}"
        )

@app.delete("/api/qdrant/documents/{id}")
async def delete_document(
    id: str, 
    agentId: Optional[str] = Query(None, description="Agent ID for ownership validation"),
    current_user: dict = Depends(get_current_user)
):
    """
    Delete document from knowledge base
    
    Validates agentId ownership before deletion to prevent unauthorized access
    
    Args:
        id: Document ID to delete
        agentId: Agent ID for ownership validation (required)
        
    Returns:
        dict: Success message with deleted document ID
        
    Technical Details:
        - Validates document belongs to specified agentId
        - Permanently removes point from collection
        - HNSW index automatically updates
        - Returns 404 if document doesn't exist
        - Returns 403 if agentId doesn't match
        
    Security:
        - Returns 403 if agentId doesn't match document owner
        - Prevents unauthorized deletions
        - Viewers are not allowed to access knowledge base
    """
    try:
        # Block viewers from accessing knowledge base
        user_role = current_user.get("role", "user")
        if user_role == "viewer":
            raise HTTPException(
                status_code=403,
                detail="Access denied. Viewers cannot access knowledge base."
            )
        # Validate agentId is provided
        if not agentId:
            raise HTTPException(
                status_code=400,
                detail="agentId query parameter is required for ownership validation"
            )
        
        # Convert ID to appropriate type
        try:
            point_id = int(id)
        except ValueError:
            point_id = id
        
        # First, retrieve existing document to verify ownership
        existing_result = qdrant_client.retrieve(
            collection_name=QDRANT_COLLECTION,
            ids=[point_id],
            with_payload=True,
            with_vectors=False
        )
        
        # Check if document exists
        if not existing_result or len(existing_result) == 0:
            raise HTTPException(
                status_code=404,
                detail="Document not found"
            )
        
        # Verify ownership - check if agentId matches
        existing_payload = existing_result[0].payload
        existing_agent_id = existing_payload.get("agentId")
        
        if existing_agent_id != agentId:
            raise HTTPException(
                status_code=403,
                detail=f"Document does not belong to agent {agentId}. Document belongs to agent {existing_agent_id}"
            )
        
        # Delete point from Qdrant collection
        # Operation is idempotent (safe to call multiple times)
        qdrant_client.delete(
            collection_name=QDRANT_COLLECTION,
            points_selector=[point_id]
        )
        
        return {
            "message": "Document deleted",
            "id": point_id
        }
        
    except Exception as e:
        logger.error(f"Error deleting document: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to delete document: {str(e)}"
        )

@app.post("/api/qdrant/search")
async def search_documents(search: SearchRequest, current_user: dict = Depends(get_current_user)):
    """
    Semantic search using vector similarity with HNSW optimization
    
    Finds documents most similar to query text using cosine similarity
    Filters results by agentId for proper data isolation
    
    Args:
        search: SearchRequest with query text, limit, and agentId (required)
        
    Returns:
        list: Top N most similar documents with similarity scores (filtered by agentId)
        
    Technical Details:
        - Query text → Gemini embedding (768D)
        - HNSW search with ef=128 (balanced speed/accuracy)
        - Filter by agentId using payload index (O(1) lookup)
        - Cosine similarity for ranking
        - Returns score (0-1, higher = more similar)
        
    HNSW Search Parameters:
        - hnsw_ef: 128 (query-time accuracy parameter)
        - Higher ef = more accurate but slower (64-512 typical)
        - Lower ef = faster but less accurate
        - Default 128 provides good balance
        
    Agent Isolation:
        - Only returns documents belonging to the specified agentId
        - Uses Qdrant payload index for fast filtering
        - Prevents cross-agent data leakage
    
    Security:
        - Viewers are not allowed to access knowledge base
    """
    try:
        # Block viewers from accessing knowledge base
        user_role = current_user.get("role", "user")
        if user_role == "viewer":
            raise HTTPException(
                status_code=403,
                detail="Access denied. Viewers cannot access knowledge base."
            )
        # Validate query
        if not search.query:
            raise HTTPException(
                status_code=400,
                detail="Query text is required"
            )
        
        # Validate agentId
        if not search.agentId:
            raise HTTPException(
                status_code=400,
                detail="agentId is required for search"
            )
        
        # Generate embedding for search query using same model as documents
        query_vector = await get_gemini_embedding(search.query)
        
        # Execute HNSW-optimized similarity search with agentId filter
        # Filter is applied before vector search for optimal performance
        results = qdrant_client.search(
            collection_name=QDRANT_COLLECTION,
            query_vector=query_vector,
            limit=search.limit,
            query_filter=Filter(
                must=[
                    FieldCondition(
                        key="agentId",
                        match=MatchValue(value=search.agentId)
                    )
                ]
            ),
            with_payload=True,  # Include document metadata
            with_vectors=False,  # Exclude vectors (not needed in results)
            search_params={
                "hnsw_ef": 128  # HNSW accuracy parameter (higher = more accurate)
            }
        )
        
        # Format results to match Express.js response
        # Each result includes: id, score (similarity), and payload
        # Results are already filtered by agentId
        return [
            {
                "id": hit.id,
                "score": hit.score,  # Cosine similarity (0-1, higher = more similar)
                "payload": hit.payload
            }
            for hit in results
        ]
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error searching documents: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to search documents: {str(e)}"
        )

# ============================================================================
#  MONGODB GENERIC DATA ENDPOINTS (2 endpoints)
# ============================================================================

# @app.get("/api/data")
# async def get_all_data():
#     """
#     Fetch all data from main MongoDB collection
    
#     Collection name specified by COLLECTION_NAME environment variable
#     Used by frontend to retrieve call analytics data
    
#     Returns:
#         list: All documents from collection, sorted by createdAt descending
        
#     Technical Details:
#         - Uses Motor async driver for non-blocking I/O
#         - Sorts newest first (createdAt: -1)
#         - Returns all documents (no pagination)
#         - Removes MongoDB _id field from results
#     """
#     try:
#         # Access collection from main database
#         collection = main_db[COLLECTION_NAME]
        
#         # Query all documents, sort by createdAt descending (newest first)
#         # to_list(None) fetches all documents (no limit)
#         cursor = collection.find({}).sort("createdAt", -1)
#         data = await cursor.to_list(length=None)
        
#         # Remove MongoDB _id field from each document for cleaner JSON
#         for doc in data:
#             if "_id" in doc:
#                 doc["_id"] = str(doc["_id"])  # Convert ObjectId to string
        
#         return data
        
#     except Exception as e:
#         logger.error(f"Error fetching data: {str(e)}")
#         raise HTTPException(
#             status_code=500,
#             detail=f"Failed to fetch data: {str(e)}"
#         )

# @app.get("/api/callData")
# async def get_call_data():
#     """
#     Fetch call logs from separate MongoDB database
    
#     Uses separate connection (MONGO_URI_CALLLOGS) to exotel_db database
#     Accesses 'call_logs' collection with flexible schema (strict: false)
    
#     Returns:
#         list: All call log documents (empty list if call logs database not configured)
        
#     Technical Details:
#         - Separate MongoDB connection for call logs
#         - Flexible schema (accepts any document structure)
#         - Used for call analytics and transcripts
#         - Returns empty list if MONGO_URI_CALLLOGS is not configured
#     """
#     try:
#         # Check if call logs database is available
#         if calllogs_db is None:
#             logger.warning("Call logs database not configured (MONGO_URI_CALLLOGS not set)")
#             return []  # Return empty list if database not available
        
#         # Access call_logs collection from separate database
#         call_logs_collection = calllogs_db[MONGO_COLLECTION_CALL_LOGS]
        
#         # Query all call logs (no filters)
#         cursor = call_logs_collection.find({})
#         data = await cursor.to_list(length=None)
        
#         # Convert MongoDB _id to string for JSON serialization
#         for doc in data:
#             if "_id" in doc:
#                 doc["_id"] = str(doc["_id"])
        
#         return data
        
#     except Exception as e:
#         logger.error(f"Error fetching call data: {str(e)}")
#         raise HTTPException(
#             status_code=500,
#             detail=f"Failed to fetch call data: {str(e)}"
#         )
    

# ============================================================================
#  SESSION ENDPOINTS (acmevoice_agent_sessions collection)
# ============================================================================

@app.get("/api/sessions", response_model=List[SessionResponse], tags=["Sessions"])
async def list_sessions(
    limit: int = Query(default=50, ge=1, le=500, description="Number of sessions to return"),
    agentId: Optional[str] = Query(None, description="Filter by agent ID"),
    userRole: Optional[str] = Query(None, description="Filter by user role"),
    isViewer: Optional[bool] = Query(None, description="Filter by viewer status"),
    current_user: dict = Depends(get_current_user)
):
    """
    List agent sessions with conversation history
    
    - Developers/Sales: see all sessions
    - Regular users: see only their sessions (filtered by email/identity)
    - Viewers: cannot access this endpoint
    
    Args:
        limit: Maximum sessions to return (default 50, max 500)
        agentId: Optional filter by agent ID
        userRole: Optional filter by user role
        isViewer: Optional filter by viewer status
        
    Returns:
        List[SessionResponse]: Sessions sorted by ended_at descending (newest first)
    """
    try:
        # Block viewers from accessing sessions
        user_role = current_user.get("role", "user")
        if user_role == "viewer":
            raise HTTPException(
                status_code=403,
                detail="Access denied. Viewers cannot access session history."
            )
        
        # Access sessions collection
        sessions_collection = main_db[MONGO_COLLECTION]
        
        # Build query filter
        query_filter = {}
        
        # Filter by agentId if provided
        if agentId:
            query_filter["agent_id"] = agentId
        
        # Filter by userRole if provided
        if userRole:
            query_filter["user_role"] = userRole
        
        # Filter by isViewer if provided
        if isViewer is not None:
            query_filter["is_viewer"] = isViewer
        
        # Regular users can only see their own sessions
        if user_role not in ["developer", "sales"]:
            user_email = current_user.get("email")
            user_id = current_user.get("userId")
            
            # Filter by user_email or user_identity matching current user
            query_filter["$or"] = [
                {"user_email": user_email},
                {"user_identity": user_id}
            ]
        
        # Query sessions, sort by ended_at descending (newest first)
        cursor = sessions_collection.find(query_filter).sort("ended_at", -1).limit(limit)
        sessions_list = await cursor.to_list(length=limit)

        # Lookup agent names for these sessions
        agent_ids = {s.get("agent_id") for s in sessions_list if s.get("agent_id")}
        agents_map: Dict[str, str] = {}
        if agent_ids:
            agents_cursor = main_db[MONGO_COLLECTION_AGENTS].find({"agentId": {"$in": list(agent_ids)}})
            agents_list = await agents_cursor.to_list(length=None)
            agents_map = {agent.get("agentId"): agent.get("name", agent.get("agentId")) for agent in agents_list}
        
        # Convert to response format
        result = []
        for session in sessions_list:
            if session.get("agent_id"):
                session["agent_name"] = agents_map.get(session.get("agent_id"))

            # Remove MongoDB _id
            if "_id" in session:
                del session["_id"]
            
            # Convert conversation messages to proper format
            conversation = []
            for msg in session.get("conversation", []):
                # Handle text field - it might be a string or a list
                text_value = msg.get("text", "")
                if isinstance(text_value, list):
                    # Join list items into a string
                    text_value = " ".join(str(item) for item in text_value)
                elif text_value is None:
                    text_value = ""
                else:
                    text_value = str(text_value)
                
                conversation.append(ConversationMessage(
                    id=msg.get("id"),
                    role=msg.get("role", "user"),
                    text=text_value,
                    turn=msg.get("turn", 0)
                ))
            
            result.append(SessionResponse(
                session_id=session.get("session_id", ""),
                room_name=session.get("room_name", ""),
                user_identity=session.get("user_identity", ""),
                conversation=conversation,
                started_at=session.get("started_at", ""),
                ended_at=session.get("ended_at", ""),
                duration_seconds=session.get("duration_seconds", 0),
                duration_hms=session.get("duration_hms", "00:00:00"),
                message_count=session.get("message_count", 0),
                timestamp=session.get("timestamp", ""),
                agent_id=session.get("agent_id"),
                agent_name=session.get("agent_name"),
                user_role=session.get("user_role"),
                is_viewer=session.get("is_viewer", False),
                language_preference=session.get("language_preference"),
                user_email=session.get("user_email"),
                user_name=session.get("user_name")
            ))
        
        return result
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error listing sessions: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to list sessions: {str(e)}"
        )
    
@app.get("/api/sessions/grouped", response_model=GroupedSessionsResponse, tags=["Sessions"])
async def get_grouped_sessions(
    limit: int = Query(default=100, ge=1, le=1000, description="Maximum total sessions to fetch"),
    agentId: Optional[str] = Query(None, description="Filter by specific agent ID"),
    current_user: dict = Depends(get_current_user)
):
    """
    Get sessions grouped by user and agent (hierarchical structure)
    
    Returns: Users → Agents → Sessions hierarchy
    
    - Developers/Sales: See all users' sessions grouped
    - Regular users: See only their own sessions grouped by agent
    - Viewers: Cannot access this endpoint
    
    Args:
        limit: Maximum total sessions to fetch (default 100, max 1000)
        agentId: Optional filter by specific agent ID
        
    Returns:
        GroupedSessionsResponse: Hierarchical structure of users → agents → sessions
    """
    try:
        # Block viewers from accessing sessions
        user_role = current_user.get("role", "user")
        if user_role == "viewer":
            raise HTTPException(
                status_code=403,
                detail="Access denied. Viewers cannot access session history."
            )
        
        # Access sessions collection
        sessions_collection = main_db[MONGO_COLLECTION]
        
        # Build query filter
        query_filter = {}
        
        # Filter by agentId if provided
        if agentId:
            query_filter["agent_id"] = agentId
        
        # Regular users can only see their own sessions
        if user_role not in ["developer", "sales"]:
            user_email = current_user.get("email")
            user_id = current_user.get("userId")
            
            query_filter["$or"] = [
                {"user_email": user_email},
                {"user_identity": user_id}
            ]
        
        # Fetch sessions (sorted by ended_at descending)
        cursor = sessions_collection.find(query_filter).sort("ended_at", -1).limit(limit)
        sessions_list = await cursor.to_list(length=limit)
        
        # Group sessions by user → agent → sessions
        users_map = {}  # {user_identity: {user_data, agents_map}}
        
        for session in sessions_list:
            # Get user identity (use email if available, otherwise user_identity)
            user_email = session.get("user_email")
            user_identity = user_email or session.get("user_identity", "unknown")
            user_name = session.get("user_name", "Unknown User")
            
            # Get agent info
            agent_id = session.get("agent_id", "unknown")
            
            # Initialize user in map if not exists
            if user_identity not in users_map:
                users_map[user_identity] = {
                    "user_email": user_email,
                    "user_name": user_name,
                    "user_identity": user_identity,
                    "agents_map": {}  # {agent_id: {agent_name, sessions[]}}
                }
            
            # Initialize agent in user's agents_map if not exists
            if agent_id not in users_map[user_identity]["agents_map"]:
                users_map[user_identity]["agents_map"][agent_id] = {
                    "agent_id": agent_id,
                    "agent_name": f"Agent {agent_id}",  # Will try to fetch real name later
                    "sessions": []
                }
            
            # Convert session to SessionResponse format
            conversation = []
            for msg in session.get("conversation", []):
                # Handle text field - it might be a string or a list
                text_value = msg.get("text", "")
                if isinstance(text_value, list):
                    # Join list items into a string
                    text_value = " ".join(str(item) for item in text_value)
                elif text_value is None:
                    text_value = ""
                else:
                    text_value = str(text_value)
                
                conversation.append(ConversationMessage(
                    id=msg.get("id"),
                    role=msg.get("role", "user"),
                    text=text_value,
                    turn=msg.get("turn", 0)
                ))
            
            session_response = SessionResponse(
                session_id=session.get("session_id", ""),
                room_name=session.get("room_name", ""),
                user_identity=session.get("user_identity", ""),
                conversation=conversation,
                started_at=session.get("started_at", ""),
                ended_at=session.get("ended_at", ""),
                duration_seconds=session.get("duration_seconds", 0),
                duration_hms=session.get("duration_hms", "00:00:00"),
                message_count=session.get("message_count", 0),
                timestamp=session.get("timestamp", ""),
                agent_id=agent_id,
                user_role=session.get("user_role"),
                is_viewer=session.get("is_viewer", False),
                language_preference=session.get("language_preference"),
                user_email=user_email,
                user_name=user_name
            )
            
            # Add session to agent's sessions list
            users_map[user_identity]["agents_map"][agent_id]["sessions"].append(session_response)
        
        # Fetch agent names from agents collection
        agents_collection = main_db[MONGO_COLLECTION_AGENTS]
        unique_agent_ids = set()
        for user_data in users_map.values():
            unique_agent_ids.update(user_data["agents_map"].keys())
        
        if unique_agent_ids:
            agents_cursor = agents_collection.find(
                {"agentId": {"$in": list(unique_agent_ids)}},
                {"agentId": 1, "name": 1}
            )
            agents_list = await agents_cursor.to_list(length=None)
            agents_names = {agent["agentId"]: agent.get("name", f"Agent {agent['agentId']}") for agent in agents_list}
            
            # Update agent names in users_map and propagate to individual sessions
            for user_data in users_map.values():
                for agent_id, agent_data in user_data["agents_map"].items():
                    resolved_name = agents_names.get(agent_id, f"Agent {agent_id}")
                    agent_data["agent_name"] = resolved_name
                    for session_obj in agent_data["sessions"]:
                        session_obj.agent_name = resolved_name
        
        # Convert to response format
        users_list = []
        total_sessions = 0
        
        for user_identity, user_data in users_map.items():
            agents_list = []
            user_total_sessions = 0
            
            for agent_id, agent_data in user_data["agents_map"].items():
                session_count = len(agent_data["sessions"])
                user_total_sessions += session_count
                
                agents_list.append(AgentSessionSummary(
                    agent_id=agent_data["agent_id"],
                    agent_name=agent_data["agent_name"],
                    session_count=session_count,
                    sessions=agent_data["sessions"]
                ))
            
            total_sessions += user_total_sessions
            
            users_list.append(UserSessionGroup(
                user_email=user_data["user_email"],
                user_name=user_data["user_name"],
                user_identity=user_data["user_identity"],
                total_sessions=user_total_sessions,
                agents=agents_list
            ))
        
        # Calculate total usage minutes from ALL sessions in system (only for developers/sales)
        # This should reflect total system usage, not just filtered sessions
        total_usage_minutes = None
        if user_role in ["developer", "sales"]:
            # Query ALL sessions in the database to get system-wide total usage
            all_sessions_cursor = sessions_collection.find({}, {"duration_seconds": 1})
            all_sessions = await all_sessions_cursor.to_list(length=None)
            
            # Calculate total from all sessions (system-wide usage)
            total_seconds = sum(
                session.get("duration_seconds", 0) 
                for session in all_sessions
            )
            total_usage_minutes = round(total_seconds / 60)
        
        return GroupedSessionsResponse(
            users=users_list,
            total_users=len(users_list),
            total_sessions=total_sessions,
            total_usage_minutes=total_usage_minutes
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting grouped sessions: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to get grouped sessions: {str(e)}"
        )

@app.get("/api/sessions/{session_id}", response_model=SessionResponse, tags=["Sessions"])
async def get_session(
    session_id: str,
    current_user: dict = Depends(get_current_user)
):
    """
    Get specific session by session_id
    
    - Developers/Sales: can access any session
    - Regular users: can only access their own sessions
    - Viewers: cannot access this endpoint
    
    Args:
        session_id: Unique session identifier
        
    Returns:
        SessionResponse: Session data with conversation history
    """
    try:
        # Block viewers from accessing sessions
        user_role = current_user.get("role", "user")
        if user_role == "viewer":
            raise HTTPException(
                status_code=403,
                detail="Access denied. Viewers cannot access session history."
            )
        
        # Access sessions collection
        sessions_collection = main_db[MONGO_COLLECTION]
        
        # Find session by session_id
        session = await sessions_collection.find_one({"session_id": session_id})
        
        if not session:
            raise HTTPException(
                status_code=404,
                detail="Session not found"
            )
        
        # Check access permissions for regular users
        if user_role not in ["developer", "sales"]:
            user_email = current_user.get("email")
            user_id = current_user.get("userId")
            
            # Check if session belongs to current user
            session_email = session.get("user_email")
            session_identity = session.get("user_identity")
            
            if session_email != user_email and session_identity != user_id:
                raise HTTPException(
                    status_code=403,
                    detail="Access denied. You can only access your own sessions."
                )
        
        # Remove MongoDB _id
        if "_id" in session:
            del session["_id"]
        
        # Convert conversation messages to proper format
        conversation = []
        for msg in session.get("conversation", []):
            # Handle text field - it might be a string or a list
            text_value = msg.get("text", "")
            if isinstance(text_value, list):
                # Join list items into a string
                text_value = " ".join(str(item) for item in text_value)
            elif text_value is None:
                text_value = ""
            else:
                text_value = str(text_value)
            
            conversation.append(ConversationMessage(
                id=msg.get("id"),
                role=msg.get("role", "user"),
                text=text_value,
                turn=msg.get("turn", 0)
            ))
        
        return SessionResponse(
            session_id=session.get("session_id", ""),
            room_name=session.get("room_name", ""),
            user_identity=session.get("user_identity", ""),
            conversation=conversation,
            started_at=session.get("started_at", ""),
            ended_at=session.get("ended_at", ""),
            duration_seconds=session.get("duration_seconds", 0),
            duration_hms=session.get("duration_hms", "00:00:00"),
            message_count=session.get("message_count", 0),
            timestamp=session.get("timestamp", ""),
            agent_id=session.get("agent_id"),
            user_role=session.get("user_role"),
            is_viewer=session.get("is_viewer", False),
            language_preference=session.get("language_preference"),
            user_email=session.get("user_email"),
            user_name=session.get("user_name")
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting session: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to get session: {str(e)}"
        )

# ============================================================================
# USER SETTINGS MONGODB ENDPOINTS (4 endpoints)
# Replacing Redis hash operations with MongoDB documents
# Commented Out as we are not using Redis anymore but keeping the code for reference
# ============================================================================

# @app.post("/api/language-set")
# async def set_language(request: LanguageSet):
#     """
#     Set language preference for a user in MongoDB
    
#     Replaces Redis operation: hSet(f"user:{userId}:settings", "language", language)
    
#     Args:
#         request: LanguageSet with userId and language
        
#     Returns:
#         dict: Success message
        
#     MongoDB Operation:
#         - Collection: user_settings
#         - Uses update_one with upsert=True
#         - Updates only the 'language' field (partial update)
#         - Creates document if userId doesn't exist
#         - Automatically updates 'updatedAt' timestamp
#     """
#     try:
#         # Validate input
#         if not request.userId or not request.language:
#             raise HTTPException(
#                 status_code=400,
#                 detail="userId and language are required"
#             )
        
#         # Access user_settings collection
#         user_settings = main_db["user_settings"]
        
#         # Update language field for user
#         # $set: Updates only specified field (preserves other fields)
#         # $setOnInsert: Sets createdAt only when creating new document
#         # $currentDate: Updates updatedAt to current timestamp
#         # upsert=True: Creates document if userId doesn't exist
#         await user_settings.update_one(
#             {"userId": request.userId},  # Filter: find by userId
#             {
#                 "$set": {
#                     "language": request.language  # Update language field
#                 },
#                 "$setOnInsert": {
#                     "createdAt": datetime.utcnow()  # Set only on first insert
#                 },
#                 "$currentDate": {
#                     "updatedAt": True  # Update to current time
#                 }
#             },
#             upsert=True  # Create if doesn't exist
#         )
        
#         return {"message": "Language set successfully"}
        
#     except HTTPException:
#         raise
#     except Exception as e:
#         print(f"Error setting language: {str(e)}")
#         raise HTTPException(
#             status_code=500,
#             detail=f"Failed to set language: {str(e)}"
#         )

# @app.post("/api/voice-set")
# async def set_voice(request: VoiceSet):
#     """
#     Set voice preference for a user in MongoDB
    
#     Replaces Redis operation: hSet(f"user:{userId}:settings", "voice", voice)
    
#     Args:
#         request: VoiceSet with userId and voice
        
#     Returns:
#         dict: Success message
        
#     Same MongoDB pattern as set_language
#     """
#     try:
#         # Validate input
#         if not request.userId or not request.voice:
#             raise HTTPException(
#                 status_code=400,
#                 detail="userId and voice are required"
#             )
        
#         # Access user_settings collection
#         user_settings = main_db["user_settings"]
        
#         # Update voice field (same pattern as language)
#         await user_settings.update_one(
#             {"userId": request.userId},
#             {
#                 "$set": {
#                     "voice": request.voice
#                 },
#                 "$setOnInsert": {
#                     "createdAt": datetime.utcnow()
#                 },
#                 "$currentDate": {
#                     "updatedAt": True
#                 }
#             },
#             upsert=True
#         )
        
#         return {"message": "Voice set successfully"}
        
#     except HTTPException:
#         raise
#     except Exception as e:
#         print(f"Error setting voice: {str(e)}")
#         raise HTTPException(
#             status_code=500,
#             detail=f"Failed to set voice: {str(e)}"
#         )

# @app.post("/api/configurations-set")
# async def set_configurations(request: ConfigurationSet):
#     """
#     Set multiple configuration fields for a user in MongoDB
    
#     Replaces Redis operation: hSet(f"user:{userId}:settings", config_dict)
    
#     Args:
#         request: ConfigurationSet with userId and optional config fields
        
#     Returns:
#         dict: Success message
        
#     Flexible Update:
#         - Only updates fields that are provided (not None)
#         - Preserves fields that are not included in request
#         - Supports partial updates (can update just one field)
        
#     Example:
#         {"userId": "123", "language": "en-US", "voice": "chirp"}
#         Only updates language and voice, leaves other fields unchanged
#     """
#     try:
#         # Validate required field
#         if not request.userId:
#             raise HTTPException(
#                 status_code=400,
#                 detail="userId is required"
#             )
        
#         # Build config dictionary with only non-None fields
#         # This allows partial updates without overwriting existing fields
#         config = {}
#         if request.language is not None:
#             config["language"] = request.language
#         if request.voice is not None:
#             config["voice"] = request.voice
#         if request.basePrompt is not None:
#             config["basePrompt"] = request.basePrompt
#         if request.greetingMessage is not None:
#             config["greetingMessage"] = request.greetingMessage
#         if request.guardrails is not None:
#             config["guardrails"] = request.guardrails
        
#         # Check if any fields to update
#         if not config:
#             raise HTTPException(
#                 status_code=400,
#                 detail="At least one configuration field must be provided"
#             )
        
#         # Access user_settings collection
#         user_settings = main_db["user_settings"]
        
#         # Update multiple fields atomically
#         await user_settings.update_one(
#             {"userId": request.userId},
#             {
#                 "$set": config,  # Update all provided fields
#                 "$setOnInsert": {
#                     "createdAt": datetime.utcnow()
#                 },
#                 "$currentDate": {
#                     "updatedAt": True
#                 }
#             },
#             upsert=True
#         )
        
#         return {"message": "Configurations set successfully"}
        
#     except HTTPException:
#         raise
#     except Exception as e:
#         print(f"Error setting configurations: {str(e)}")
#         raise HTTPException(
#             status_code=500,
#             detail=f"Failed to set configurations: {str(e)}"
#         )

# @app.get("/api/user-settings/{userId}")
# async def get_user_settings(userId: str):
#     """
#     Get all settings for a user from MongoDB
    
#     Replaces Redis operation: hGetAll(f"user:{userId}:settings")
    
#     Args:
#         userId: User identifier
        
#     Returns:
#         dict: All user settings fields
        
#     Response includes:
#         - language, voice, basePrompt, greetingMessage, guardrails
#         - createdAt, updatedAt timestamps
#         - Returns empty dict {} if user not found (matches Redis behavior)
#     """
#     try:
#         # Validate input
#         if not userId:
#             raise HTTPException(
#                 status_code=400,
#                 detail="userId is required"
#             )
        
#         # Access user_settings collection
#         user_settings = main_db["user_settings"]
        
#         # Find user settings document
#         settings = await user_settings.find_one({"userId": userId})
        
#         # Return empty dict if user not found (matches Redis hGetAll behavior)
#         if not settings:
#             return {}
        
#         # Remove MongoDB _id field
#         if "_id" in settings:
#             del settings["_id"]
        
#         # Convert datetime objects to ISO string for JSON
#         if "createdAt" in settings:
#             settings["createdAt"] = settings["createdAt"].isoformat()
#         if "updatedAt" in settings:
#             settings["updatedAt"] = settings["updatedAt"].isoformat()
        
#         return settings
        
#     except HTTPException:
#         raise
#     except Exception as e:
#         print(f"Error getting user settings: {str(e)}")
#         raise HTTPException(
#             status_code=500,
#             detail=f"Failed to get user settings: {str(e)}"
#         )

# ============================================================================
#  AUTHENTICATION HELPERS
# ============================================================================

# Viewer Session Management Functions
VIEWER_SESSION_TTL_MINUTES = 30  # Default 30 minutes
# VIEWER_SESSION_MAX_EXTENSION_MINUTES = 120  # Maximum total session duration (2 hours)

def generate_viewer_token() -> str:
    """Generate a secure random token for viewer session"""
    return secrets.token_urlsafe(32)

def hash_viewer_token(token: str) -> str:   
    """Hash viewer token for storage"""
    return hashlib.sha256(token.encode()).hexdigest()

# async def create_viewer_session(session_data: ViewerSessionCreate) -> Dict[str, Any]:
#     """
#     Create a new viewer session OR reuse existing valid session
    
#     CRITICAL FIXES:
#     1. Properly reuses valid unexpired sessions
#     2. All datetime fields are datetime objects (not strings)
#     3. Detailed logging for debugging
#     4. Validates datetime objects before MongoDB insert
    
#     Args:
#         session_data: ViewerSessionCreate with session metadata
        
#     Returns:
#         dict: Session document with sessionId, token, expiresAt, etc.
#     """
#     if roles_db is None:
#         logger.error("❌ Roles database not initialized")
#         raise HTTPException(status_code=500, detail="Roles database not initialized")
    
#     viewer_sessions = roles_db[MONGO_COLLECTION_VIEWER_SESSIONS]
#     now = datetime.utcnow()  # Always naive UTC
    
#     # Extract email from deviceInfo
#     email = None
#     if session_data.deviceInfo and isinstance(session_data.deviceInfo, dict):
#         email = session_data.deviceInfo.get("email")
    
#     # Check for existing valid session
#     existing_session = None
#     if email:
#         logger.info(f"🔍 Checking for existing session for email: {email}")
        
#         # Find most recent UNEXPIRED session
#         existing_session = await viewer_sessions.find_one(
#             {
#                 "deviceInfo.email": email,
#                 "expiresAt": {"$gt": now}  # Only unexpired sessions
#             },
#             sort=[("expiresAt", -1)]  # Get one with most time remaining
#         )
        
#         if existing_session:
#             expires_at = _parse_mongo_datetime(existing_session.get("expiresAt"))
#             if expires_at:
#                 time_remaining = (expires_at - now).total_seconds()
#                 logger.info(f"✅ Found existing VALID session: {existing_session.get('sessionId')} "
#                            f"with {time_remaining}s remaining")
    
#     # Reuse existing session if found and valid
#     if existing_session:
#         session_id = existing_session.get("sessionId")
        
#         # Generate new token (rotate on reuse for security)
#         new_token = generate_viewer_token()
#         new_token_hash = hash_viewer_token(new_token)
        
#         logger.info(f"🔄 Rotating token for existing session: {session_id}")
        
#         # Update session with new token and last accessed time
#         update_set = {
#             "lastAccessedAt": now,  # ⚠️ MUST be datetime object
#             "schemaVersion": 2,
#             "token": new_token_hash,
#         }
        
#         # Validate expiresAt and fix if needed
#         expires_at = _parse_mongo_datetime(existing_session.get("expiresAt"))
#         if not expires_at:
#             logger.error(f"⚠️  Existing session has invalid expiresAt, fixing...")
#             expires_at = now + timedelta(minutes=VIEWER_SESSION_TTL_MINUTES)
#             update_set["expiresAt"] = expires_at  # ⚠️ MUST be datetime object
        
#         # Update in database
#         await viewer_sessions.update_one(
#             {"sessionId": session_id},
#             {
#                 "$set": update_set,
#                 "$unset": {
#                     "extensions": "",
#                     "events": "",
#                     "contentAccessed": "",
#                     "status": "",
#                     "extended": "",
#                     "totalDuration": "",
#                 },
#             }
#         )
        
#         # Fetch updated session
#         updated_session = await viewer_sessions.find_one({"sessionId": session_id})
        
#         if not updated_session:
#             logger.error("❌ Failed to reload session after update")
#             raise HTTPException(status_code=500, detail="Failed to refresh session")
        
#         # Prepare response
#         if "_id" in updated_session:
#             del updated_session["_id"]
        
#         updated_session["token"] = new_token  # Return plain token (not hash)
        
#         # Convert datetime to ISO strings
#         for field in ["createdAt", "expiresAt", "lastAccessedAt"]:
#             if field in updated_session and isinstance(updated_session[field], datetime):
#                 updated_session[field] = updated_session[field].isoformat()
        
#         logger.info(f"✅ Reusing existing session: {session_id}")
#         return updated_session
    
#     # No valid session found - create new one
#     session_id = secrets.token_urlsafe(16)
#     token = generate_viewer_token()
#     token_hash = hash_viewer_token(token)
    
#     logger.info(f"🆕 Creating NEW viewer session: {session_id}")
    
#     # Calculate expiration
#     expires_at = now + timedelta(minutes=VIEWER_SESSION_TTL_MINUTES)
    
#     logger.info(f"⏰ Session times: created={now.isoformat()}, expires={expires_at.isoformat()}")
    
#     # Create session document (CRITICAL: all datetime fields must be datetime objects)
#     session_doc = {
#         "schemaVersion": 2,
#         "sessionId": session_id,
#         "token": token_hash,
#         "source": session_data.source or "site",
#         "agentId": session_data.agentId,
#         "utm_campaign": session_data.utm_campaign,
#         "deviceInfo": session_data.deviceInfo or {},
#         "geoInfo": session_data.geoInfo or {},
#         "createdAt": now,  # ⚠️ MUST be datetime object
#         "expiresAt": expires_at,  # ⚠️ MUST be datetime object
#         "lastAccessedAt": now,  # ⚠️ MUST be datetime object
#         "baseTtlMinutes": VIEWER_SESSION_TTL_MINUTES,
#         "extensionCount": 0,
#         "totalExtendedMinutes": 0,
#         "lastExtendedAt": None,
#         "lastExtendedBy": None,
#     }
    
#     # CRITICAL VALIDATION: Ensure all datetime fields are datetime objects
#     datetime_fields = ["createdAt", "expiresAt", "lastAccessedAt"]
#     for field in datetime_fields:
#         if not isinstance(session_doc[field], datetime):
#             logger.error(f"❌ CRITICAL: {field} is not datetime object: {type(session_doc[field])}")
#             raise ValueError(f"{field} must be datetime object, got {type(session_doc[field])}")
    
#     # Insert into database
#     try:
#         result = await viewer_sessions.insert_one(session_doc)
#         logger.info(f"✅ Session created: {session_id} (MongoDB ID: {result.inserted_id})")
        
#         # Record analytics event
#         await record_viewer_session_event(
#             session_id=session_id,
#             event_type="session_start",
#             data={"source": session_doc.get("source"), "agentId": session_doc.get("agentId")},
#         )
#     except Exception as e:
#         logger.error(f"❌ Failed to insert session: {str(e)}", exc_info=True)
#         raise HTTPException(status_code=500, detail=f"Failed to create session: {str(e)}")
    
#     # Return session with plain token
#     session_doc["token"] = token  # Replace hash with plain token
#     return session_doc

async def create_viewer_session(session_data: ViewerSessionCreate) -> Dict[str, Any]:
    if roles_db is None:
        logger.error("❌ Roles database not initialized")
        raise HTTPException(status_code=500, detail="Roles database not initialized")

    viewer_sessions = roles_db[MONGO_COLLECTION_VIEWER_SESSIONS]
    now = datetime.utcnow()  # Naive UTC datetime

    # Extract email from deviceInfo (if present)
    email = None
    if session_data.deviceInfo and isinstance(session_data.deviceInfo, dict):
        email = session_data.deviceInfo.get("email")

    # Try to find an existing UNEXPIRED session for this email
    existing_session = None
    if email:
        logger.info(f"🔍 Checking for existing unexpired session for email: {email}")
        existing_session = await viewer_sessions.find_one(
            {
                "deviceInfo.email": email,
                "expiresAt": {"$gt": now}
            },
            sort=[("expiresAt", -1)]  # Prefer the session with the most time left
        )

    if existing_session:
        session_id = existing_session["sessionId"]
        logger.info(f"✅ Reusing existing valid session: {session_id}")

        # Generate a fresh token (rotate for security)
        new_token = generate_viewer_token()
        new_token_hash = hash_viewer_token(new_token)

        # Update token and last access time
        await viewer_sessions.update_one(
            {"sessionId": session_id},
            {
                "$set": {
                    "token": new_token_hash,
                    "lastAccessedAt": now,
                    "schemaVersion": 2
                }
            }
        )

        # Reload the updated document
        updated_session = await viewer_sessions.find_one({"sessionId": session_id})
        if not updated_session:
            raise HTTPException(status_code=500, detail="Failed to reload session after token rotation")

        # Attach the new plain token for response
        updated_session["token"] = new_token

    else:
        # No valid existing session → create a brand new one
        session_id = secrets.token_urlsafe(16)
        token = generate_viewer_token()
        token_hash = hash_viewer_token(token)

        expires_at = now + timedelta(minutes=VIEWER_SESSION_TTL_MINUTES)

        logger.info(f"🆕 Creating new viewer session: {session_id}")

        session_doc = {
            "schemaVersion": 2,
            "sessionId": session_id,
            "token": token_hash,
            "source": session_data.source or "site",
            "agentId": session_data.agentId,
            "utm_campaign": session_data.utm_campaign,
            "deviceInfo": session_data.deviceInfo or {},
            "geoInfo": session_data.geoInfo or {},
            "createdAt": now,
            "expiresAt": expires_at,
            "lastAccessedAt": now,
            "baseTtlMinutes": VIEWER_SESSION_TTL_MINUTES,
            "extensionCount": 0,
            "totalExtendedMinutes": 0,
            "lastExtendedAt": None,
            "lastExtendedBy": None,
        }

        # Insert new session
        await viewer_sessions.insert_one(session_doc)

        # Record analytics event
        await record_viewer_session_event(
            session_id=session_id,
            event_type="session_start",
            data={"source": session_doc.get("source"), "agentId": session_doc.get("agentId")},
        )

        session_doc["token"] = token  # Replace hash with plain token for response
        updated_session = session_doc

    # Clean up response: remove MongoDB _id and convert datetimes to ISO strings
    if "_id" in updated_session:
        del updated_session["_id"]

    for field in ["createdAt", "expiresAt", "lastAccessedAt", "lastExtendedAt"]:
        val = updated_session.get(field)
        if isinstance(val, datetime):
            updated_session[field] = val.isoformat()
        elif val is None and field != "lastExtendedAt":
            updated_session[field] = now.isoformat()

    return updated_session

# async def extend_viewer_session(session_id: str, minutes: int, extended_by: str) -> Dict[str, Any]:
#     """
#     Extend a viewer session by adding minutes to expiration time
    
#     CRITICAL FIXES:
#     1. Works with EXPIRED sessions (extends from now)
#     2. Works with ACTIVE sessions (extends from current expiry)
#     3. Ensures all datetime fields are datetime objects (not strings)
#     4. Proper logging for debugging
    
#     Args:
#         session_id: Viewer session ID or email
#         minutes: Number of minutes to extend (15 or 30)
#         extended_by: User ID of sales/developer extending
        
#     Returns:
#         dict: Updated session document
#     """
#     if roles_db is None:
#         raise HTTPException(status_code=500, detail="Roles database not initialized")
    
#     viewer_sessions = roles_db[MONGO_COLLECTION_VIEWER_SESSIONS]
#     now = datetime.utcnow()  # Always naive UTC
    
#     logger.info(f"🔄 Attempting to extend session: {session_id} by {minutes} minutes")
    
#     # Try finding by sessionId first
#     session = await viewer_sessions.find_one({"sessionId": session_id})
    
#     # If not found, try by email
#     if not session:
#         logger.info(f"🔍 Session not found by ID, searching by email: {session_id}")
#         session = await viewer_sessions.find_one(
#             {"deviceInfo.email": session_id},
#             sort=[("createdAt", -1)]
#         )
    
#     if not session:
#         logger.error(f"❌ Session not found: {session_id}")
#         raise HTTPException(status_code=404, detail="Viewer session not found")
    
#     actual_session_id = session.get("sessionId")
#     logger.info(f"✅ Found session: {actual_session_id}")
    
#     # Parse current expiration (CRITICAL: must handle both expired and active sessions)
#     expires_at = _parse_mongo_datetime(session.get("expiresAt"))
    
#     if not expires_at:
#         logger.warning(f"⚠️  Session {actual_session_id} has INVALID expiresAt, using NOW as base")
#         expires_at = now
#         was_expired = True
#     else:
#         # Check if currently expired
#         was_expired = now >= expires_at
#         logger.info(f"📊 Session status: {'EXPIRED' if was_expired else 'ACTIVE'} "
#                    f"(expires_at: {expires_at.isoformat()}, now: {now.isoformat()})")
    
#     # Calculate new expiration
#     if was_expired:
#         # Extend from NOW if expired
#         new_expires_at = now + timedelta(minutes=minutes)
#         logger.info(f"⏰ EXPIRED session - extending from NOW: {now.isoformat()} + {minutes}m = {new_expires_at.isoformat()}")
#     else:
#         # Extend from current expiry if still active
#         new_expires_at = expires_at + timedelta(minutes=minutes)
#         logger.info(f"⏰ ACTIVE session - extending from expiry: {expires_at.isoformat()} + {minutes}m = {new_expires_at.isoformat()}")
    
#     # Update extension counters
#     base_minutes = _viewer_session_base_minutes(session)
#     current_extended = _viewer_session_total_extended_minutes(session)
#     new_total_extended = current_extended + minutes
    
#     extension_count = session.get("extensionCount", 0)
#     if not isinstance(extension_count, int):
#         extension_count = 0
#     new_extension_count = extension_count + 1
    
#     logger.info(f"📈 Extension stats: count {extension_count} → {new_extension_count}, "
#                f"total minutes {current_extended} → {new_total_extended}")
    
#     # CRITICAL: All datetime fields MUST be datetime objects, NOT strings
#     update_data = {
#         "schemaVersion": 2,
#         "expiresAt": new_expires_at,  # ⚠️ MUST be datetime object
#         "lastAccessedAt": now,  # ⚠️ MUST be datetime object
#         "baseTtlMinutes": base_minutes,
#         "extensionCount": new_extension_count,
#         "totalExtendedMinutes": new_total_extended,
#         "lastExtendedAt": now,  # ⚠️ MUST be datetime object
#         "lastExtendedBy": extended_by,
#     }
    
#     # Validate all datetime fields (CRITICAL CHECK)
#     for field in ["expiresAt", "lastAccessedAt", "lastExtendedAt"]:
#         if not isinstance(update_data[field], datetime):
#             logger.error(f"❌ CRITICAL ERROR: {field} is not datetime object: {type(update_data[field])}")
#             raise HTTPException(status_code=500, detail=f"Internal error: {field} must be datetime")
    
#     # Update session in database
#     await viewer_sessions.update_one(
#         {"sessionId": actual_session_id},
#         {
#             "$set": update_data,
#             "$unset": {
#                 "extensions": "",
#                 "events": "",
#                 "contentAccessed": "",
#                 "status": "",
#                 "extended": "",
#                 "totalDuration": "",
#             },
#         }
#     )
    
#     # Record analytics event
#     await record_viewer_session_event(
#         session_id=actual_session_id,
#         event_type="session_extended",
#         data={"minutes": minutes, "extendedBy": extended_by, "wasExpired": was_expired},
#         actor=extended_by,
#     )
    
#     logger.info(f"✅ Session extended successfully: {actual_session_id}")
    
#     # Fetch and return updated session
#     updated_session = await viewer_sessions.find_one({"sessionId": actual_session_id})
    
#     if "_id" in updated_session:
#         del updated_session["_id"]
    
#     # Convert datetime to ISO strings for response
#     for field in ["createdAt", "expiresAt", "lastAccessedAt", "lastExtendedAt"]:
#         if field in updated_session and isinstance(updated_session[field], datetime):
#             updated_session[field] = updated_session[field].isoformat()
    
#     return updated_session

async def extend_viewer_session(session_id: str, minutes: int, extended_by: str) -> Dict[str, Any]:
    if roles_db is None:
        raise HTTPException(status_code=500, detail="Roles database not initialized")

    viewer_sessions = roles_db[MONGO_COLLECTION_VIEWER_SESSIONS]
    now = datetime.utcnow()  # Naive UTC

    logger.info(f"🔄 Extending viewer session: {session_id} by {minutes} minutes (by {extended_by})")

    # Find session by sessionId first, fallback to email if not found
    session = await viewer_sessions.find_one({"sessionId": session_id})

    if not session:
        # Fallback: search by email in deviceInfo
        session = await viewer_sessions.find_one(
            {"deviceInfo.email": session_id},
            sort=[("createdAt", -1)]
        )

    if not session:
        raise HTTPException(status_code=404, detail="Viewer session not found")

    actual_session_id = session["sessionId"]
    logger.info(f"✅ Found session to extend: {actual_session_id}")

    # Parse current expiresAt safely
    current_expires_at = _parse_mongo_datetime(session.get("expiresAt"))
    if not current_expires_at:
        logger.warning(f"Invalid expiresAt in session {actual_session_id}, resetting from now")
        current_expires_at = now

    # Determine if session was already expired
    was_expired = now >= current_expires_at
    if was_expired:
        new_expires_at = now + timedelta(minutes=minutes)
        logger.info(f"Session was EXPIRED → extending from NOW")
    else:
        new_expires_at = current_expires_at + timedelta(minutes=minutes)
        logger.info(f"Session was ACTIVE → adding {minutes} minutes to current expiry")

    # Update extension counters
    current_extended_minutes = session.get("totalExtendedMinutes", 0) or 0
    new_total_extended = current_extended_minutes + minutes

    current_extension_count = session.get("extensionCount", 0) or 0
    new_extension_count = current_extension_count + 1

    # Prepare update
    update_data = {
        "expiresAt": new_expires_at,          # datetime object
        "lastAccessedAt": now,                # datetime object
        "lastExtendedAt": now,                # datetime object
        "lastExtendedBy": extended_by,
        "totalExtendedMinutes": new_total_extended,
        "extensionCount": new_extension_count,
        "schemaVersion": 2
    }

    # Perform update
    await viewer_sessions.update_one(
        {"sessionId": actual_session_id},
        {"$set": update_data}
    )

    # Record analytics event
    await record_viewer_session_event(
        session_id=actual_session_id,
        event_type="session_extended",
        data={
            "minutes": minutes,
            "extendedBy": extended_by,
            "wasExpired": was_expired,
            "previousExpiry": current_expires_at.isoformat(),
            "newExpiry": new_expires_at.isoformat()
        },
        actor=extended_by
    )

    logger.info(f"✅ Session {actual_session_id} extended successfully. New expiry: {new_expires_at.isoformat()}")

    # Reload updated session
    updated_session = await viewer_sessions.find_one({"sessionId": actual_session_id})
    if not updated_session:
        raise HTTPException(status_code=500, detail="Failed to reload extended session")

    # Clean response
    if "_id" in updated_session:
        del updated_session["_id"]

    # Convert datetime fields to ISO strings for response
    for field in ["createdAt", "expiresAt", "lastAccessedAt", "lastExtendedAt"]:
        val = updated_session.get(field)
        if isinstance(val, datetime):
            updated_session[field] = val.isoformat()

    return updated_session


# ============================================================================
#  AGENT CONFIGURATION CRUD ENDPOINTS (5 endpoints)
# ============================================================================

@app.post("/api/agents", response_model=AgentResponse, tags=["Agents"])
async def create_agent(agent: AgentCreate, current_user: dict = Depends(require_role(["developer", "sales"]))):
    """
    Create new agent with full configuration
    
    Args:
        agent: AgentCreate with all configuration fields
        
    Returns:
        AgentResponse: Created agent with generated agentId
        
    Technical Details:
        - Generates unique agentId using timestamp
        - Stores all configuration fields in MongoDB
        - Sets createdAt and updatedAt timestamps
    """
    try:
        # Validate required fields
        if not agent.name or not agent.description:
            raise HTTPException(
                status_code=400,
                detail="Name and description are required"
            )
        
        # Generate unique agentId using timestamp
        agent_id = str(int(datetime.now().timestamp() * 1000))
        
        # Access agents collection
        agents = main_db[MONGO_COLLECTION_AGENTS]
        
        # Create agent document
        agent_doc = {
            "agentId": agent_id,
            "name": agent.name,
            "description": agent.description,
            "language": agent.language,
            "voice": agent.voice,
            "speed": agent.speed,
            "temperature": agent.temperature,
            "basePrompt": agent.basePrompt,
            "greeting": agent.greeting,
            "guardrails": agent.guardrails,
            "companyName": agent.companyName,
            "companyProfile": agent.companyProfile,
            "viewerEnabled": agent.viewerEnabled,
            "createdAt": datetime.utcnow(),
            "updatedAt": datetime.utcnow()
        }
        
        # Insert into MongoDB
        await agents.insert_one(agent_doc)
        logger.info(f"✅ Agent created successfully: agentId={agent_id}, name={agent.name}, database={MONGO_URI.split('/')[-1].split('?')[0]}")
        
        # Verify the agent was saved
        verify_agent = await agents.find_one({"agentId": agent_id})
        if not verify_agent:
            logger.error(f"❌ WARNING: Agent {agent_id} was inserted but cannot be found! Database sync issue.")
        else:
            logger.info(f"✅ Verified: Agent {agent_id} exists in database")
        
        # Convert to response format
        agent_doc["createdAt"] = agent_doc["createdAt"].isoformat()
        agent_doc["updatedAt"] = agent_doc["updatedAt"].isoformat()
        
        # Remove MongoDB _id
        if "_id" in agent_doc:
            del agent_doc["_id"]
        
        return AgentResponse(**agent_doc)
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error creating agent: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to create agent: {str(e)}"
        )

# @app.get("/api/agents", response_model=List[AgentResponse], tags=["Agents"])
# async def list_agents(current_user: dict = Depends(get_current_user)):
#     """
#     List agents with their configurations
#     - Developers and Admins: see all agents
#     - Regular users: see only their assigned agents
    
#     Returns:
#         List[AgentResponse]: Filtered agents sorted by createdAt descending
#     """
#     try:
#         # Access agents collection
#         agents_collection = main_db[MONGO_COLLECTION_AGENTS]
        
#         # Get user role and assigned agents
#         user_role = current_user.get("role", "user")
#         assigned_agents = current_user.get("assignedAgents") or []
        
#         # Ensure assigned_agents is a list
#         if not isinstance(assigned_agents, list):
#             assigned_agents = []
        
#         # Build query filter
#         query_filter = {}
        
#         # Viewers can only see viewer-enabled agents
#         if user_role == "viewer":
#             query_filter = {"viewerEnabled": True}
#         # Regular users can only see their assigned agents
#         elif user_role not in ["developer", "sales"]:
#             if assigned_agents and len(assigned_agents) > 0:
#                 # Filter by assigned agent IDs
#                 query_filter = {"agentId": {"$in": assigned_agents}}
#             else:
#                 # User has no assigned agents, return empty list
#                 return []
#         # Developers and Admins can see all agents (no filter)
        
#         # Query agents with filter, sort by createdAt descending (newest first)
#         cursor = agents_collection.find(query_filter).sort("createdAt", -1)
#         agents_list = await cursor.to_list(length=None)
        
#         # Convert to response format
#         result = []
#         for agent in agents_list:
#             # Remove MongoDB _id
#             if "_id" in agent:
#                 del agent["_id"]
            
#             # Set default viewerEnabled if not present (backward compatibility)
#             if "viewerEnabled" not in agent:
#                 agent["viewerEnabled"] = False
            
#             # Convert datetime to ISO string
#             if "createdAt" in agent and isinstance(agent["createdAt"], datetime):
#                 agent["createdAt"] = agent["createdAt"].isoformat()
#             if "updatedAt" in agent and isinstance(agent["updatedAt"], datetime):
#                 agent["updatedAt"] = agent["updatedAt"].isoformat()
            
#             result.append(AgentResponse(**agent))
        
#         return result
        
#     except HTTPException:
#         raise
#     except Exception as e:
#         logger.error(f"Error listing agents: {str(e)}")
#         raise HTTPException(
#             status_code=500,
#             detail=f"Failed to list agents: {str(e)}"
#         )

@app.get("/api/agents", tags=["Agents"])
async def list_agents(current_user: dict = Depends(get_current_user)):
    """
    List agents with their configurations
    - Developers, Admins: see all agents with full configuration
    - Viewers: see all agents with limited configuration (no company info, no knowledge base/product catalogue access)
    - Regular users: see only their assigned agents with full configuration
    
    Returns:
        List[AgentResponse] or List[AgentViewerResponse]: Filtered agents sorted by createdAt descending
    """
    try:
        # Access agents collection
        agents_collection = main_db[MONGO_COLLECTION_AGENTS]
        
        # Get user role and assigned agents
        user_role = current_user.get("role", "user")
        assigned_agents = current_user.get("assignedAgents") or []
        is_viewer = user_role == "viewer"
        
        # Ensure assigned_agents is a list
        if not isinstance(assigned_agents, list):
            assigned_agents = []
        
        # Build query filter
        query_filter = {}
        
        # Viewers, Developers, and Admins can see all agents (no filter)
        # Regular users can only see their assigned agents
        if user_role not in ["developer", "sales", "viewer"]:
            if assigned_agents and len(assigned_agents) > 0:
                # Filter by assigned agent IDs
                query_filter = {"agentId": {"$in": assigned_agents}}
            else:
                # User has no assigned agents, return empty list
                return []
        # Developers and Admins can see all agents (no filter)
        
        # Query agents with filter, sort by createdAt descending (newest first)
        cursor = agents_collection.find(query_filter).sort("createdAt", -1)
        agents_list = await cursor.to_list(length=None)
        
        # Convert to response format based on user role
        result = []
        for agent in agents_list:
            # Remove MongoDB _id
            if "_id" in agent:
                del agent["_id"]
            
            # For viewers, return limited response with sanitized basePrompt
            if is_viewer:
                # Sanitize basePrompt to remove company context
                original_base_prompt = agent.get("basePrompt", "")
                company_name = agent.get("companyName", "")
                company_profile = agent.get("companyProfile", "")
                sanitized_base_prompt = sanitize_base_prompt_for_viewer(
                    original_base_prompt, 
                    company_name, 
                    company_profile
                )
                
                viewer_response = AgentViewerResponse(
                    agentId=agent.get("agentId", ""),
                    name=agent.get("name", ""),
                    description=agent.get("description", ""),
                    basePrompt=sanitized_base_prompt,
                    greeting=agent.get("greeting", ""),
                    guardrails=agent.get("guardrails", "")
                )
                result.append(viewer_response)
            else:
                # For developers, sales, and regular users, return full response
                # Set default viewerEnabled if not present (backward compatibility)
                if "viewerEnabled" not in agent:
                    agent["viewerEnabled"] = False
                
                # Convert datetime to ISO string
                if "createdAt" in agent and isinstance(agent["createdAt"], datetime):
                    agent["createdAt"] = agent["createdAt"].isoformat()
                if "updatedAt" in agent and isinstance(agent["updatedAt"], datetime):
                    agent["updatedAt"] = agent["updatedAt"].isoformat()
                
                result.append(AgentResponse(**agent))
        
        logger.info(f"list_agents: user_role={user_role}, returned {len(result)} agents")
        return result
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error listing agents: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to list agents: {str(e)}"
        )

@app.get("/api/agents/{agentId}", tags=["Agents"])
async def get_agent(agentId: str, current_user: dict = Depends(get_current_user)):
    """
    Get specific agent configuration by agentId
    - Developers, Admins: get full agent configuration
    - Viewers: get limited agent configuration (no company info, no knowledge base/product catalogue access)
    - Regular users: can only access their assigned agents with full configuration
    
    Args:
        agentId: Unique agent identifier
        
    Returns:
        AgentResponse or AgentViewerResponse: Agent configuration based on user role
        
    Error Handling:
        - Returns 404 if agent not found
        - Returns 403 if user doesn't have access to this agent
    """
    try:
        # Validate input
        if not agentId:
            raise HTTPException(
                status_code=400,
                detail="agentId is required"
            )
        
        # Get user role and assigned agents
        user_role = current_user.get("role", "user")
        assigned_agents = current_user.get("assignedAgents") or []
        is_viewer = user_role == "viewer"
        
        # Ensure assigned_agents is a list
        if not isinstance(assigned_agents, list):
            assigned_agents = []
        
        # Access agents collection
        agents = main_db[MONGO_COLLECTION_AGENTS]
        
        # Find agent by agentId
        agent = await agents.find_one({"agentId": agentId})
        
        # Check if agent exists
        if not agent:
            raise HTTPException(
                status_code=404,
                detail="Agent not found"
            )
        
        # Check access permissions
        # Viewers, Developers, and Admins can access any agent
        # Track agent access for viewer sessions (analytics stored separately)
        if user_role == "viewer" and current_user.get("isViewer", False):
            session_data = current_user.get("sessionData", {})
            session_id = session_data.get("sessionId")
            if session_id and roles_db is not None:
                viewer_sessions = roles_db[MONGO_COLLECTION_VIEWER_SESSIONS]
                now = datetime.utcnow()
                await viewer_sessions.update_one(
                    {"sessionId": session_id},
                    {"$set": {"lastAccessedAt": now}}
                )
                await record_viewer_session_event(
                    session_id=session_id,
                    event_type="agent_accessed",
                    data={"agentId": agentId},
                )
        # Regular users can only access their assigned agents
        elif user_role not in ["developer", "sales", "viewer"]:
            if agentId not in assigned_agents:
                raise HTTPException(
                    status_code=403,
                    detail="Access denied. You don't have permission to access this agent."
                )
        # Developers, Admins, and Viewers can access any agent (no check needed)
        
        # Remove MongoDB _id
        if "_id" in agent:
            del agent["_id"]
        
        # Return appropriate response based on user role
        if is_viewer:
            # Return limited response for viewers with sanitized basePrompt
            # Sanitize basePrompt to remove company context
            original_base_prompt = agent.get("basePrompt", "")
            company_name = agent.get("companyName", "")
            company_profile = agent.get("companyProfile", "")
            sanitized_base_prompt = sanitize_base_prompt_for_viewer(
                original_base_prompt, 
                company_name, 
                company_profile
            )
            
            return AgentViewerResponse(
                agentId=agent.get("agentId", ""),
                name=agent.get("name", ""),
                description=agent.get("description", ""),
                basePrompt=sanitized_base_prompt,
                greeting=agent.get("greeting", ""),
                guardrails=agent.get("guardrails", "")
            )
        else:
            # Return full response for developers, sales, and regular users
            # Set default viewerEnabled if not present (backward compatibility)
            if "viewerEnabled" not in agent:
                agent["viewerEnabled"] = False
            
            # Convert datetime to ISO string
            if "createdAt" in agent and isinstance(agent["createdAt"], datetime):
                agent["createdAt"] = agent["createdAt"].isoformat()
            if "updatedAt" in agent and isinstance(agent["updatedAt"], datetime):
                agent["updatedAt"] = agent["updatedAt"].isoformat()
            
            return AgentResponse(**agent)
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting agent: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to get agent: {str(e)}"
        )

@app.put("/api/agents/{agentId}", response_model=AgentResponse, tags=["Agents"])
async def update_agent(agentId: str, agent_update: AgentUpdate, current_user: dict = Depends(require_role(["developer", "sales", "user", "viewer"]))):
    """
    Update agent configuration (partial update supported)
    
    Args:
        agentId: Unique agent identifier
        agent_update: AgentUpdate with fields to update (all optional)
        
    Returns:
        AgentResponse: Updated agent configuration
        
    Technical Details:
        - Only updates fields that are provided (not None)
        - Preserves fields that are not included in request
        - Automatically updates updatedAt timestamp
        - Regular users and viewers can only update: language, voice, speed, temperature
        - Regular users and viewers cannot update: name, description, basePrompt, greeting, guardrails, companyName, companyProfile, viewerEnabled
        - Developers and sales can update all fields
    """
    try:
        # Validate input
        if not agentId:
            raise HTTPException(
                status_code=400,
                detail="agentId is required"
            )
        
        # Get user role to determine field restrictions
        user_role = current_user.get("role", "user")
        is_limited_user = user_role in ["user", "viewer"]  # Users and viewers have limited permissions
        
        # Define allowed fields for limited users (users and viewers)
        limited_user_allowed_fields = {"language", "voice", "speed", "temperature"}
        limited_user_restricted_fields = {"name", "description", "basePrompt", "greeting", "guardrails", "companyName", "companyProfile", "viewerEnabled"}
        
        # Build update dictionary with only non-None fields
        update_fields = {}
        
        # Check for restricted fields if user is a limited user (user or viewer)
        if is_limited_user:
            restricted_fields_provided = []
            if agent_update.name is not None:
                restricted_fields_provided.append("name")
            if agent_update.description is not None:
                restricted_fields_provided.append("description")
            if agent_update.basePrompt is not None:
                restricted_fields_provided.append("basePrompt")
            if agent_update.greeting is not None:
                restricted_fields_provided.append("greeting")
            if agent_update.guardrails is not None:
                restricted_fields_provided.append("guardrails")
            if agent_update.companyName is not None:
                restricted_fields_provided.append("companyName")
            if agent_update.companyProfile is not None:
                restricted_fields_provided.append("companyProfile")
            if agent_update.viewerEnabled is not None:
                restricted_fields_provided.append("viewerEnabled")
            
            if restricted_fields_provided:
                raise HTTPException(
                    status_code=403,
                    detail=f"Access denied. Users and viewers can only update: {', '.join(limited_user_allowed_fields)}. Restricted fields: {', '.join(restricted_fields_provided)}"
                )
        
        # Add allowed fields to update_fields
        if agent_update.name is not None:
            update_fields["name"] = agent_update.name
        if agent_update.description is not None:
            update_fields["description"] = agent_update.description
        if agent_update.language is not None:
            update_fields["language"] = agent_update.language
        if agent_update.voice is not None:
            update_fields["voice"] = agent_update.voice
        if agent_update.speed is not None:
            update_fields["speed"] = agent_update.speed
        if agent_update.temperature is not None:
            update_fields["temperature"] = agent_update.temperature
        if agent_update.basePrompt is not None:
            update_fields["basePrompt"] = agent_update.basePrompt
        if agent_update.greeting is not None:
            update_fields["greeting"] = agent_update.greeting
        if agent_update.guardrails is not None:
            update_fields["guardrails"] = agent_update.guardrails
        if agent_update.companyName is not None:
            update_fields["companyName"] = agent_update.companyName
        if agent_update.companyProfile is not None:
            update_fields["companyProfile"] = agent_update.companyProfile
        if agent_update.viewerEnabled is not None:
            update_fields["viewerEnabled"] = agent_update.viewerEnabled
        
        # Check if any fields to update
        if not update_fields:
            raise HTTPException(
                status_code=400,
                detail="At least one field must be provided for update"
            )
        
        # Access agents collection
        agents = main_db[MONGO_COLLECTION_AGENTS]
        
        # Check if agent exists
        existing_agent = await agents.find_one({"agentId": agentId})
        if not existing_agent:
            raise HTTPException(
                status_code=404,
                detail="Agent not found"
            )
        
        # Update agent with provided fields
        await agents.update_one(
            {"agentId": agentId},
            {
                "$set": update_fields,
                "$currentDate": {
                    "updatedAt": True
                }
            }
        )
        
        # Fetch updated agent
        updated_agent = await agents.find_one({"agentId": agentId})
        
        # Remove MongoDB _id
        if "_id" in updated_agent:
            del updated_agent["_id"]
        
        # Convert datetime to ISO string
        if "createdAt" in updated_agent and isinstance(updated_agent["createdAt"], datetime):
            updated_agent["createdAt"] = updated_agent["createdAt"].isoformat()
        if "updatedAt" in updated_agent and isinstance(updated_agent["updatedAt"], datetime):
            updated_agent["updatedAt"] = updated_agent["updatedAt"].isoformat()
        
        return AgentResponse(**updated_agent)
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error updating agent: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to update agent: {str(e)}"
        )

@app.delete("/api/agents/{agentId}", tags=["Agents"])
async def delete_agent(agentId: str, current_user: dict = Depends(require_role(["developer", "sales"]))):
    """
    Delete agent by agentId
    
    Args:
        agentId: Unique agent identifier
        
    Returns:
        dict: Success message with deleted agentId
        
    Error Handling:
        - Returns 404 if agent not found
    """
    try:
        # Validate input
        if not agentId:
            raise HTTPException(
                status_code=400,
                detail="agentId is required"
            )
        
        # Access agents collection
        agents = main_db[MONGO_COLLECTION_AGENTS]
        
        # Check if agent exists
        agent = await agents.find_one({"agentId": agentId})
        if not agent:
            raise HTTPException(
                status_code=404,
                detail="Agent not found"
            )
        
        # Delete agent
        result = await agents.delete_one({"agentId": agentId})
        
        if result.deleted_count == 0:
            raise HTTPException(
                status_code=404,
                detail="Agent not found"
            )
        
        return {
            "message": "Agent deleted successfully",
            "agentId": agentId
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error deleting agent: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to delete agent: {str(e)}"
        )

# ============================================================================
#  PRODUCT CATALOG ENDPOINTS (4 endpoints)
# ============================================================================

class CatalogFileCreate(BaseModel):
    """Request model for creating catalog file"""
    agentId: str = Field(..., description="Agent ID to associate file with")
    name: str = Field(..., description="File name")
    originalName: str = Field(..., description="Original file name")
    type: str = Field(..., description="File MIME type")
    size: int = Field(..., description="File size in bytes")
    content: str = Field(..., description="File content (base64 or text)")

class CatalogFileUpdate(BaseModel):
    """Request model for updating catalog file"""
    name: Optional[str] = Field(None, description="File name")
    originalName: Optional[str] = Field(None, description="Original file name")
    type: Optional[str] = Field(None, description="File MIME type")
    size: Optional[int] = Field(None, description="File size in bytes")
    content: Optional[str] = Field(None, description="File content (base64 or text)")


@app.post("/api/product-catalog", tags=["Product Catalog"])
async def create_catalog_file(file: CatalogFileCreate, current_user: dict = Depends(get_current_user)):
    """
    Create new catalog file for an agent in Qdrant with HNSW indexing
    
    Process:
        1. Generate embedding from file content using Gemini
        2. Store in Qdrant with metadata in payload
        3. Use HNSW indexing for fast similarity search
    
    Security:
        - Viewers are not allowed to access product catalogue
    """
    try:
        # Block viewers from accessing product catalogue
        user_role = current_user.get("role", "user")
        if user_role == "viewer":
            raise HTTPException(
                status_code=403,
                detail="Access denied. Viewers cannot access product catalogue."
            )
        file_id = str(int(datetime.now().timestamp() * 1000))
        uploaded_at = datetime.utcnow()
        
        # Generate embedding from file content
        # Use file name + content for better semantic understanding
        text_to_embed = f"{file.name} {file.content[:5000]}"  # Limit content for embedding
        embedding = await get_gemini_embedding(text_to_embed)
        
        # Create point structure for Qdrant insertion
        point = PointStruct(
            id=file_id,
            vector=embedding,
            payload={
                "agentId": file.agentId,
                "fileId": file_id,
                "name": file.name,
                "originalName": file.originalName,
                "type": file.type,
                "size": file.size,
                "content": file.content,  # Store full content in payload
                "uploadedAt": uploaded_at.isoformat(),
                "lastModified": uploaded_at.isoformat()
            }
        )
        
        # Insert into Qdrant collection with HNSW indexing
        qdrant_client.upsert(
            collection_name=QDRANT_COLLECTION_PRODUCT_CATALOG,
            points=[point]
        )
        
        return {
            "agentId": file.agentId,
            "fileId": file_id,
            "name": file.name,
            "originalName": file.originalName,
            "type": file.type,
            "size": file.size,
            "uploadedAt": uploaded_at.isoformat(),
            "lastModified": uploaded_at.isoformat()
        }
    except Exception as e:
        logger.error(f"Error creating catalog file: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to create catalog file: {str(e)}"
        )

@app.get("/api/product-catalog/{agentId}", tags=["Product Catalog"])
async def get_catalog_files(agentId: str, current_user: dict = Depends(get_current_user)):
    """
    Get all catalog files for an agent from Qdrant
    
    Uses Qdrant scroll API with filter to get all files for a specific agent
    
    Security:
        - Viewers are not allowed to access product catalogue
    """
    try:
        # Block viewers from accessing product catalogue
        user_role = current_user.get("role", "user")
        if user_role == "viewer":
            raise HTTPException(
                status_code=403,
                detail="Access denied. Viewers cannot access product catalogue."
            )
        # Use Qdrant scroll with filter for agentId
        # Note: scroll method uses scroll_filter, not query_filter
        scroll_filter = Filter(
            must=[
                FieldCondition(
                    key="agentId",
                    match=MatchValue(value=agentId)
                )
            ]
        )
        
        # Execute scroll query on Qdrant collection
        result = qdrant_client.scroll(
            collection_name=QDRANT_COLLECTION_PRODUCT_CATALOG,
            scroll_filter=scroll_filter,
            limit=1000,  # Adjust based on expected max files per agent
            with_payload=True,
            with_vectors=False
        )
        
        files = []
        for point in result[0]:  # result is tuple (points, next_page_offset)
            payload = point.payload
            files.append({
                "fileId": payload.get("fileId", str(point.id)),
                "agentId": payload.get("agentId"),
                "name": payload.get("name"),
                "originalName": payload.get("originalName"),
                "type": payload.get("type"),
                "size": payload.get("size"),
                "uploadedAt": payload.get("uploadedAt"),
                "lastModified": payload.get("lastModified")
            })
        
        # Sort by uploadedAt descending (newest first)
        files.sort(key=lambda x: x.get("uploadedAt", ""), reverse=True)
        
        return files
    except Exception as e:
        logger.error(f"Error getting catalog files: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to get catalog files: {str(e)}"
        )

@app.put("/api/product-catalog/{agentId}/{fileId}", tags=["Product Catalog"])
async def update_catalog_file(agentId: str, fileId: str, file_update: CatalogFileUpdate, current_user: dict = Depends(get_current_user)):
    """
    Update catalog file in Qdrant with HNSW indexing
    
    Verifies agentId matches before update for security.
    Regenerates embedding if content is updated.
    
    Args:
        agentId: Agent ID that owns the file
        fileId: File ID to update
        file_update: CatalogFileUpdate with fields to update (all optional)
    
    Security:
        - Viewers are not allowed to access product catalogue
    """
    try:
        # Block viewers from accessing product catalogue
        user_role = current_user.get("role", "user")
        if user_role == "viewer":
            raise HTTPException(
                status_code=403,
                detail="Access denied. Viewers cannot access product catalogue."
            )
        # First verify the file exists and belongs to the agent
        result = qdrant_client.retrieve(
            collection_name=QDRANT_COLLECTION_PRODUCT_CATALOG,
            ids=[fileId],
            with_payload=True
        )
        
        if not result or len(result) == 0:
            raise HTTPException(
                status_code=404,
                detail="File not found"
            )
        
        # Verify agentId matches
        existing_payload = result[0].payload
        if existing_payload.get("agentId") != agentId:
            raise HTTPException(
                status_code=403,
                detail="File does not belong to this agent"
            )
        
        # Build updated payload (merge existing with updates)
        updated_payload = {
            "agentId": agentId,
            "fileId": fileId,
            "name": file_update.name if file_update.name is not None else existing_payload.get("name"),
            "originalName": file_update.originalName if file_update.originalName is not None else existing_payload.get("originalName"),
            "type": file_update.type if file_update.type is not None else existing_payload.get("type"),
            "size": file_update.size if file_update.size is not None else existing_payload.get("size"),
            "content": file_update.content if file_update.content is not None else existing_payload.get("content"),
            "uploadedAt": existing_payload.get("uploadedAt"),
            "lastModified": datetime.utcnow().isoformat()
        }
        
        # Regenerate embedding if content or name changed
        content_str = str(updated_payload['content'])[:5000] if updated_payload['content'] else ''
        text_to_embed = f"{updated_payload['name']} {content_str}"
        embedding = await get_gemini_embedding(text_to_embed)
        
        # Create updated point
        point = PointStruct(
            id=fileId,
            vector=embedding,
            payload=updated_payload
        )
        
        # Upsert to update the point
        qdrant_client.upsert(
            collection_name=QDRANT_COLLECTION_PRODUCT_CATALOG,
            points=[point]
        )
        
        return {
            "agentId": agentId,
            "fileId": fileId,
            "name": updated_payload["name"],
            "originalName": updated_payload["originalName"],
            "type": updated_payload["type"],
            "size": updated_payload["size"],
            "uploadedAt": updated_payload["uploadedAt"],
            "lastModified": updated_payload["lastModified"]
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error updating catalog file: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to update catalog file: {str(e)}"
        )

@app.delete("/api/product-catalog/{agentId}/{fileId}", tags=["Product Catalog"])
async def delete_catalog_file(agentId: str, fileId: str, current_user: dict = Depends(get_current_user)):
    """
    Delete catalog file from Qdrant
    
    Verifies agentId matches before deletion for security
    
    Security:
        - Viewers are not allowed to access product catalogue
    """
    try:
        # Block viewers from accessing product catalogue
        user_role = current_user.get("role", "user")
        if user_role == "viewer":
            raise HTTPException(
                status_code=403,
                detail="Access denied. Viewers cannot access product catalogue."
            )
        # First verify the file exists and belongs to the agent
        result = qdrant_client.retrieve(
            collection_name=QDRANT_COLLECTION_PRODUCT_CATALOG,
            ids=[fileId],
            with_payload=True
        )
        
        if not result or len(result) == 0:
            raise HTTPException(
                status_code=404,
                detail="File not found"
            )
        
        # Verify agentId matches
        file_payload = result[0].payload
        if file_payload.get("agentId") != agentId:
            raise HTTPException(
                status_code=403,
                detail="File does not belong to this agent"
            )
        
        # Delete point from Qdrant collection
        qdrant_client.delete(
            collection_name=QDRANT_COLLECTION_PRODUCT_CATALOG,
            points_selector=[fileId]
        )
        
        return {"message": "File deleted successfully", "fileId": fileId}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error deleting catalog file: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to delete catalog file: {str(e)}"
        )

@app.post("/api/product-catalog/search", tags=["Product Catalog"])
async def search_product_catalog(search: SearchRequest, agentId: Optional[str] = Query(None), current_user: dict = Depends(get_current_user)):
    """
    Semantic search in product catalog using HNSW indexing
    
    Uses vector similarity search to find relevant product catalog files
    Can optionally filter by agentId
    
    Args:
        search: Search request with query text and limit
        agentId: Optional agent ID to filter results
    
    Returns:
        List of matching catalog files with similarity scores
    
    Security:
        - Viewers are not allowed to access product catalogue
    """
    try:
        # Block viewers from accessing product catalogue
        user_role = current_user.get("role", "user")
        if user_role == "viewer":
            raise HTTPException(
                status_code=403,
                detail="Access denied. Viewers cannot access product catalogue."
            )
        # Generate embedding from search query
        query_embedding = await get_gemini_embedding(search.query)
        
        # Build filter if agentId is provided
        query_filter = None
        if agentId:
            query_filter = Filter(
                must=[
                    FieldCondition(
                        key="agentId",
                        match=MatchValue(value=agentId)
                    )
                ]
            )
        
        # Perform vector similarity search with HNSW indexing
        results = qdrant_client.search(
            collection_name=QDRANT_COLLECTION_PRODUCT_CATALOG,
            query_vector=query_embedding,
            query_filter=query_filter,
            limit=search.limit,
            with_payload=True,
            score_threshold=0.5  # Minimum similarity score
        )
        
        # Format results
        search_results = []
        for result in results:
            payload = result.payload
            search_results.append({
                "fileId": payload.get("fileId", str(result.id)),
                "agentId": payload.get("agentId"),
                "name": payload.get("name"),
                "originalName": payload.get("originalName"),
                "type": payload.get("type"),
                "size": payload.get("size"),
                "score": result.score,  # Similarity score
                "uploadedAt": payload.get("uploadedAt")
            })
        
        return {
            "query": search.query,
            "results": search_results,
            "count": len(search_results)
        }
    except Exception as e:
        logger.error(f"Error searching product catalog: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to search product catalog: {str(e)}"
        )

# ============================================================================
#  ROLES API ENDPOINTS
# ============================================================================

@app.post("/api/viewer/session", response_model=ViewerSessionResponse, tags=["Viewer"])
async def create_viewer_session_endpoint(session_data: ViewerSessionCreate):
    """
    Create a new viewer session with 30-minute TTL
    
    This endpoint allows anonymous visitors to start a time-boxed viewing session.
    No authentication required - this is the entry point for viewers.
    
    Args:
        session_data: ViewerSessionCreate with optional metadata (source, agentId, etc.)
        
    Returns:
        ViewerSessionResponse: Session data with token and expiration info
    """
    try:
        session_doc = await create_viewer_session(session_data)
        
        # Calculate time remaining
        now = datetime.utcnow()
        expires_at = _parse_mongo_datetime(session_doc.get("expiresAt")) or (now + timedelta(minutes=VIEWER_SESSION_TTL_MINUTES))
        
        time_remaining = int((expires_at - now).total_seconds())
        if time_remaining < 0:
            time_remaining = 0
        
        return ViewerSessionResponse(
            sessionId=session_doc["sessionId"],
            token=session_doc["token"],
            expiresAt=expires_at.isoformat() if isinstance(expires_at, datetime) else session_doc.get("expiresAt", ""),
            timeRemaining=time_remaining,
            createdAt=session_doc.get("createdAt", datetime.utcnow()).isoformat() if isinstance(session_doc.get("createdAt"), datetime) else session_doc.get("createdAt", "")
        )
    except Exception as e:
        logger.error(f"Error creating viewer session: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to create viewer session: {str(e)}")

# @app.get("/api/viewer/session/me", response_model=ViewerSessionInfo, tags=["Viewer"])
# async def get_viewer_session_info(current_user: dict = Depends(get_current_user)):
#     """
#     Get current viewer session information
    
#     Returns session details including time remaining, status, etc.
#     Works for both:
#     1. Anonymous viewer sessions (viewer tokens)
#     2. Firebase-authenticated visitor/viewer users (Firebase tokens)
#     """
#     now = datetime.utcnow()
#     user_role = current_user.get("role", "")
#     user_email = current_user.get("email", "")
#     user_id = current_user.get("userId", "")
#     user_name = current_user.get("name", "")
    
#     # Check if this is a viewer token session (anonymous viewer)
#     if current_user.get("isViewer", False):
#         session_data = current_user.get("sessionData", {})
        
#         # Calculate time remaining
#         expires_at = _parse_mongo_datetime(session_data.get("expiresAt")) or (now + timedelta(minutes=VIEWER_SESSION_TTL_MINUTES))
        
#         time_remaining = int((expires_at - now).total_seconds())
#         if time_remaining < 0:
#             time_remaining = 0
        
#         # Extract email, userId, and name from deviceInfo if available
#         device_info = session_data.get("deviceInfo", {})
#         original_session_id = session_data.get("sessionId", "")
#         session_id = original_session_id  # Default to original sessionId
#         session_user_id = None
#         session_name = None
        
#         # Use email as sessionId if available, and extract userId (Firebase UID) and name
#         if isinstance(device_info, dict):
#             email = device_info.get("email")
#             if email:
#                 session_id = email
#             session_user_id = device_info.get("firebase_uid")  # Firebase UID from login
#             session_name = device_info.get("name")  # User name from login
        
#         # ✅ FIX: Always convert createdAt to string before returning
#         created_at = session_data.get("createdAt", "")
#         if isinstance(created_at, datetime):
#             created_at_str = created_at.isoformat()
#         elif isinstance(created_at, str):
#             created_at_str = created_at
#         else:
#             # Fallback: use current time if createdAt is missing or invalid
#             created_at_str = now.isoformat()
        
#         return ViewerSessionInfo(
#             sessionId=session_id,  # Email if available, otherwise original sessionId
#             userId=session_user_id,  # Firebase UID from deviceInfo if available
#             name=session_name,  # User name from deviceInfo if available
#             source=session_data.get("source"),
#             agentId=session_data.get("agentId"),
#             createdAt=created_at_str,  # ✅ Now always a string
#             expiresAt=expires_at.isoformat(),
#             timeRemaining=time_remaining,
#             extended=_viewer_session_is_extended(session_data),
#             totalDuration=_viewer_session_total_duration_seconds(session_data),
#             status=_viewer_session_status(session_data, now)
#         )
    
#     # Handle Firebase-authenticated visitor/viewer users
#     elif user_role in ["visitor", "viewer"]:
#         if not user_email:
#             raise HTTPException(status_code=400, detail="Email is required for visitor/viewer session lookup")
        
#         if roles_db is None:
#             raise HTTPException(status_code=500, detail="Roles database not initialized")
        
#         viewer_sessions = roles_db[MONGO_COLLECTION_VIEWER_SESSIONS]
        
#         # Look up viewer session by email in deviceInfo
#         # Prefer an unexpired session with the latest expiry time
#         session = await viewer_sessions.find_one(
#             {"deviceInfo.email": user_email, "expiresAt": {"$gt": now}},
#             sort=[("expiresAt", -1), ("createdAt", -1)]
#         )
#         # Fallback for legacy records where expiresAt might not be a Date type
#         if not session:
#             session = await viewer_sessions.find_one(
#                 {"deviceInfo.email": user_email},
#                 sort=[("createdAt", -1)]
#             )
        
#         if not session:
#             # No viewer session found - create one based on user's login
#             logger.info(f"No viewer session found for {user_email}, creating one")
            
#             session_data = ViewerSessionCreate(
#                 source="google_auth",
#                 agentId=None,
#                 utm_campaign=None,
#                 deviceInfo={
#                     "email": user_email,
#                     "name": user_name,
#                     "firebase_uid": user_id,
#                     "authenticated_via": "google"
#                 },
#                 geoInfo=None
#             )
            
#             session_doc = await create_viewer_session(session_data)
#             session = session_doc
#             logger.info(f"Created viewer session for Firebase-authenticated user: {user_email}")
        
#         # Remove MongoDB _id
#         if "_id" in session:
#             del session["_id"]
        
#         # Calculate time remaining
#         expires_at = _parse_mongo_datetime(session.get("expiresAt")) or (now + timedelta(minutes=VIEWER_SESSION_TTL_MINUTES))
        
#         time_remaining = int((expires_at - now).total_seconds())
#         if time_remaining < 0:
#             time_remaining = 0
        
#         # ✅ FIX: Always convert createdAt to string before returning
#         created_at = session.get("createdAt")
#         if isinstance(created_at, datetime):
#             created_at_str = created_at.isoformat()
#         elif isinstance(created_at, str):
#             created_at_str = created_at
#         else:
#             # Fallback: use current time if createdAt is missing or invalid
#             created_at_str = now.isoformat()
        
#         # Extract session info
#         device_info = session.get("deviceInfo", {})
#         original_session_id = session.get("sessionId", "")
#         session_id = original_session_id
#         if isinstance(device_info, dict) and device_info.get("email"):
#             session_id = device_info.get("email")
        
#         return ViewerSessionInfo(
#             sessionId=session_id,
#             userId=user_id,
#             name=user_name,
#             source=session.get("source", "google_auth"),
#             agentId=session.get("agentId"),
#             createdAt=created_at_str,  # ✅ Now always a string
#             expiresAt=expires_at.isoformat(),
#             timeRemaining=time_remaining,
#             extended=_viewer_session_is_extended(session),
#             totalDuration=_viewer_session_total_duration_seconds(session),
#             status=_viewer_session_status(session, now)
#         )
#     else:
#         raise HTTPException(status_code=403, detail="This endpoint is only for viewer/visitor sessions")

@app.get("/api/viewer/session/me", response_model=ViewerSessionInfo, tags=["Viewer"])
async def get_viewer_session_info(current_user: dict = Depends(get_current_user)):
    """
    Get current viewer session information
    
    FIXED LOGIC:
    1. Properly calculates time remaining (can be negative for expired)
    2. Accurate status determination
    3. Works for both anonymous and Firebase-authenticated viewers
    """
    now = datetime.utcnow()
    user_role = current_user.get("role", "")
    user_email = current_user.get("email", "")
    user_id = current_user.get("userId", "")
    user_name = current_user.get("name", "")
    
    logger.info(f"📊 Getting session info for: {user_email} (role: {user_role})")
    
    # Handle anonymous viewer token session
    if current_user.get("isViewer", False):
        session_data = current_user.get("sessionData", {})
        session_id = session_data.get("sessionId", "unknown")
        
        # Parse expiration
        expires_at = _parse_mongo_datetime(session_data.get("expiresAt"))
        
        if not expires_at:
            logger.error(f"❌ Session {session_id} has INVALID expiresAt")
            expires_at = now + timedelta(minutes=VIEWER_SESSION_TTL_MINUTES)
        
        # Calculate time remaining (can be negative)
        time_remaining_seconds = int((expires_at - now).total_seconds())
        time_remaining = max(0, time_remaining_seconds)  # Show 0 for expired
        is_expired = time_remaining_seconds <= 0
        
        logger.info(f"📊 Anonymous session {session_id}: "
                   f"expires={expires_at.isoformat()}, "
                   f"remaining={time_remaining}s, "
                   f"expired={is_expired}")
        
        # Extract device info
        device_info = session_data.get("deviceInfo", {})
        display_session_id = session_id
        session_user_id = None
        session_name = None
        
        if isinstance(device_info, dict):
            email = device_info.get("email")
            if email:
                display_session_id = email
            session_user_id = device_info.get("firebase_uid")
            session_name = device_info.get("name")
        
        # Format createdAt
        created_at = session_data.get("createdAt", now)
        if isinstance(created_at, datetime):
            created_at_str = created_at.isoformat()
        else:
            created_at_str = str(created_at) if created_at else now.isoformat()
        
        # Determine status
        status = _viewer_session_status(session_data, now)
        
        return ViewerSessionInfo(
            sessionId=display_session_id,
            userId=session_user_id,
            name=session_name,
            source=session_data.get("source"),
            agentId=session_data.get("agentId"),
            createdAt=created_at_str,
            expiresAt=expires_at.isoformat(),
            timeRemaining=time_remaining,
            extended=_viewer_session_is_extended(session_data),
            totalDuration=_viewer_session_total_duration_seconds(session_data),
            status=status
        )
    
    # Handle Firebase-authenticated viewer/visitor
    elif user_role in ["visitor", "viewer"]:
        if not user_email:
            raise HTTPException(status_code=400, detail="Email required for session lookup")
        
        if roles_db is None:
            raise HTTPException(status_code=500, detail="Roles database not initialized")
        
        viewer_sessions = roles_db[MONGO_COLLECTION_VIEWER_SESSIONS]
        
        logger.info(f"🔍 Looking up Firebase viewer session for: {user_email}")
        
        # Prefer a valid (unexpired) session; fall back to latest for legacy/diagnostics.
        session = await viewer_sessions.find_one(
            {
                "$or": [
                    {"deviceInfo.firebase_uid": user_id},
                    {"deviceInfo.email": user_email},
                ],
                "expiresAt": {"$gt": now},
            },
            sort=[("expiresAt", -1), ("createdAt", -1)],
        )

        if not session:
            session = await viewer_sessions.find_one(
                {
                    "$or": [
                        {"deviceInfo.firebase_uid": user_id},
                        {"deviceInfo.email": user_email},
                    ]
                },
                sort=[("createdAt", -1)],
            )

        if not session:
            # No session found - create one
            logger.info(f"🆕 No session found, creating for: {user_email}")

            session_data = ViewerSessionCreate(
                source="google_auth",
                agentId=None,
                utm_campaign=None,
                deviceInfo={
                    "email": user_email,
                    "name": user_name,
                    "firebase_uid": user_id,
                    "authenticated_via": "google"
                },
                geoInfo=None
            )

            session_doc = await create_viewer_session(session_data)
            session = session_doc
        
        # Remove MongoDB _id
        if "_id" in session:
            del session["_id"]
        
        session_id = session.get("sessionId", "unknown")
        
        # Parse expiration
        expires_at = _parse_mongo_datetime(session.get("expiresAt"))
        
        if not expires_at:
            logger.error(f"❌ Session {session_id} has INVALID expiresAt, creating new session")
            
            # Create new session
            session_data = ViewerSessionCreate(
                source="google_auth",
                agentId=None,
                utm_campaign=None,
                deviceInfo={
                    "email": user_email,
                    "name": user_name,
                    "firebase_uid": user_id,
                    "authenticated_via": "google"
                },
                geoInfo=None
            )
            
            session_doc = await create_viewer_session(session_data)
            session = session_doc
            expires_at = _parse_mongo_datetime(session.get("expiresAt"))
        
        # Calculate time remaining
        time_remaining_seconds = int((expires_at - now).total_seconds())
        time_remaining = max(0, time_remaining_seconds)
        is_expired = time_remaining_seconds <= 0
        
        logger.info(f"📊 Firebase session {session_id}: "
                   f"expires={expires_at.isoformat()}, "
                   f"remaining={time_remaining}s, "
                   f"expired={is_expired}")
        
        # Format createdAt
        created_at = session.get("createdAt", now)
        if isinstance(created_at, datetime):
            created_at_str = created_at.isoformat()
        else:
            created_at_str = str(created_at) if created_at else now.isoformat()
        
        # Extract display info
        device_info = session.get("deviceInfo", {})
        display_session_id = session_id
        if isinstance(device_info, dict) and device_info.get("email"):
            display_session_id = device_info.get("email")
        
        # Determine status
        status = _viewer_session_status(session, now)
        
        return ViewerSessionInfo(
            sessionId=display_session_id,
            userId=user_id,
            name=user_name,
            source=session.get("source", "google_auth"),
            agentId=session.get("agentId"),
            createdAt=created_at_str,
            expiresAt=expires_at.isoformat(),
            timeRemaining=time_remaining,
            extended=_viewer_session_is_extended(session),
            totalDuration=_viewer_session_total_duration_seconds(session),
            status=status
        )
    else:
        raise HTTPException(status_code=403, detail="This endpoint is only for viewer sessions")


@app.post("/api/viewer/session/{sessionId}/extend", response_model=ViewerSessionInfo, tags=["Viewer"])
async def extend_viewer_session_endpoint(
    sessionId: str,
    extend_request: ViewerSessionExtend,
    current_user: dict = Depends(require_role(["developer", "sales"]))
):
    """
    Extend a viewer session by adding minutes (Sales/Developer only)
    
    Allows sales or developer to extend a viewer's session by 15 or 30 minutes.
    Maximum total session duration is 2 hours (120 minutes).
    
    Args:
        sessionId: Viewer session ID to extend
        extend_request: ViewerSessionExtend with minutes (15 or 30)
        current_user: Current authenticated sales/developer
        
    Returns:
        ViewerSessionInfo: Updated session information
    """
    # try:
    #     extended_by = current_user.get("userId", current_user.get("email", "unknown"))
    #     updated_session = await extend_viewer_session(sessionId, extend_request.minutes, extended_by)
        
    #     # Calculate time remaining
    #     now = datetime.utcnow()
    #     expires_at = _parse_mongo_datetime(updated_session.get("expiresAt")) or (now + timedelta(minutes=VIEWER_SESSION_TTL_MINUTES))
        
    #     time_remaining = int((expires_at - now).total_seconds())
    #     if time_remaining < 0:
    #         time_remaining = 0
        
    #     # Extract email, userId, and name from deviceInfo if available
    #     device_info = updated_session.get("deviceInfo", {})
    #     original_session_id = updated_session.get("sessionId", "")
    #     session_id = original_session_id  # Default to original sessionId
    #     user_id = None
    #     name = None
        
    #     # Use email as sessionId if available, and extract userId (Firebase UID) and name
    #     if isinstance(device_info, dict):
    #         email = device_info.get("email")
    #         if email:
    #             session_id = email
    #         user_id = device_info.get("firebase_uid")  # Firebase UID from login
    #         name = device_info.get("name")  # User name from login
        
    #     # ✅ FIX: Always convert createdAt to string before returning
    #     created_at = updated_session.get("createdAt", "")
    #     if isinstance(created_at, datetime):
    #         created_at_str = created_at.isoformat()
    #     elif isinstance(created_at, str):
    #         created_at_str = created_at
    #     else:
    #         # Fallback: use current time if createdAt is missing or invalid
    #         created_at_str = now.isoformat()
        
    #     return ViewerSessionInfo(
    #         sessionId=session_id,  # Email if available, otherwise original sessionId
    #         userId=user_id,  # Firebase UID from deviceInfo if available
    #         name=name,  # User name from deviceInfo if available
    #         source=updated_session.get("source"),
    #         agentId=updated_session.get("agentId"),
    #         createdAt=created_at_str,  # ✅ Now always a string
    #         expiresAt=expires_at.isoformat(),
    #         timeRemaining=time_remaining,
    #         extended=_viewer_session_is_extended(updated_session),
    #         totalDuration=_viewer_session_total_duration_seconds(updated_session),
    #         status=_viewer_session_status(updated_session, now)
    #     )
    # except HTTPException:
    #     raise
    # except Exception as e:
    #     logger.error(f"Error extending viewer session: {str(e)}")
    #     raise HTTPException(status_code=500, detail=f"Failed to extend viewer session: {str(e)}")
    try:
        extended_by = current_user.get("userId") or current_user.get("email", "unknown")
        
        # Call the fixed extend_viewer_session function
        updated_session = await extend_viewer_session(sessionId, extend_request.minutes, extended_by)
        
        # Calculate time remaining for response
        now = datetime.utcnow()
        expires_at = _parse_mongo_datetime(updated_session.get("expiresAt"))
        if not expires_at:
            expires_at = now + timedelta(minutes=VIEWER_SESSION_TTL_MINUTES)
        
        time_remaining = int((expires_at - now).total_seconds())
        if time_remaining < 0:
            time_remaining = 0
        
        # Extract display info (email as sessionId if available)
        device_info = updated_session.get("deviceInfo", {})
        display_session_id = updated_session.get("sessionId", "")
        user_id = None
        name = None
        
        if isinstance(device_info, dict):
            email_in_device = device_info.get("email")
            if email_in_device:
                display_session_id = email_in_device
            user_id = device_info.get("firebase_uid")
            name = device_info.get("name")
        
        # Ensure createdAt is string
        created_at_str = updated_session.get("createdAt", now.isoformat())
        if isinstance(created_at_str, datetime):
            created_at_str = created_at_str.isoformat()
        
        return ViewerSessionInfo(
            sessionId=display_session_id,
            userId=user_id,
            name=name,
            source=updated_session.get("source"),
            agentId=updated_session.get("agentId"),
            createdAt=created_at_str,
            expiresAt=updated_session.get("expiresAt", ""),
            timeRemaining=time_remaining,
            extended=_viewer_session_is_extended(updated_session),
            totalDuration=_viewer_session_total_duration_seconds(updated_session),
            status=_viewer_session_status(updated_session, now)
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error extending viewer session: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to extend viewer session: {str(e)}")

@app.get("/api/viewer/sessions", response_model=List[ViewerSessionInfo], tags=["Viewer"])
async def list_viewer_sessions(
    current_user: dict = Depends(require_role(["developer", "sales"]))
):
    """
    List all viewer sessions (Developer/Admin only)
    
    Returns:
        List[ViewerSessionInfo]: All viewer sessions sorted by createdAt descending
    """
    try:
        if roles_db is None:
            raise HTTPException(status_code=500, detail="Roles database not initialized")
        
        viewer_sessions = roles_db[MONGO_COLLECTION_VIEWER_SESSIONS]
        # Query all viewer sessions and sort by createdAt descending
        cursor = viewer_sessions.find({}).sort("createdAt", -1)
        sessions_list = await cursor.to_list(length=None)
        
        result = []
        now = datetime.utcnow()
        
        for session in sessions_list:
            # Remove MongoDB _id
            if "_id" in session:
                del session["_id"]
            
            # Calculate time remaining
            expires_at = _parse_mongo_datetime(session.get("expiresAt")) or (now + timedelta(minutes=VIEWER_SESSION_TTL_MINUTES))
            
            time_remaining = int((expires_at - now).total_seconds())
            if time_remaining < 0:
                time_remaining = 0
            
            # Convert createdAt to ISO string
            created_at = session.get("createdAt", now)
            if isinstance(created_at, datetime):
                created_at_str = created_at.isoformat()
            else:
                created_at_str = str(created_at)
            
            # Extract email, userId, and name from deviceInfo if available
            device_info = session.get("deviceInfo", {})
            original_session_id = session.get("sessionId", "")
            session_id = original_session_id  # Default to original sessionId
            user_id = None
            name = None
            
            # Use email as sessionId if available, and extract userId (Firebase UID) and name
            if isinstance(device_info, dict):
                email = device_info.get("email")
                if email:
                    session_id = email
                user_id = device_info.get("firebase_uid")  # Firebase UID from login
                name = device_info.get("name")  # User name from login
            
            # Build ViewerSessionInfo
            session_info = ViewerSessionInfo(
                sessionId=session_id,  # Email if available, otherwise original sessionId
                userId=user_id,  # Firebase UID from deviceInfo if available
                name=name,  # User name from deviceInfo if available
                source=session.get("source"),
                agentId=session.get("agentId"),
                createdAt=created_at_str,
                expiresAt=expires_at.isoformat(),
                timeRemaining=time_remaining,
                extended=_viewer_session_is_extended(session),
                totalDuration=_viewer_session_total_duration_seconds(session),
                status=_viewer_session_status(session, now)
            )
            result.append(session_info)
        
        return result
        
    except Exception as e:
        logger.error(f"Error listing viewer sessions: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to list viewer sessions: {str(e)}")


# Legacy block below intentionally commented out to avoid duplicate endpoint
# async def authenticate_google(auth_request: GoogleAuthRequest):
#     """
#     Authenticate user with Google Sign-In token
    
#     If email is whitelisted: Returns authenticated user with their role
#     If email is NOT whitelisted: Creates viewer session (30-minute access)
    
#     Args:
#         auth_request: GoogleAuthRequest with Firebase ID token
        
#     Returns:
#         AuthResponse: User data and authentication token (Firebase token for whitelisted, viewer token for non-whitelisted)
#     """
#     try:
#         # Verify Firebase token
#         decoded_token = verify_id_token(auth_request.idToken)
#         user_id = decoded_token.get("uid")
#         email = decoded_token.get("email", "")
#         name = decoded_token.get("name", email.split("@")[0] if email else "User")
        
#         if not user_id:
#             raise HTTPException(status_code=401, detail="Invalid token: no UID")
        
#         if not email:
#             raise HTTPException(status_code=401, detail="Invalid token: no email")
        
#         if roles_db is None:
#             raise HTTPException(status_code=500, detail="Roles database not initialized")
        
#         users = roles_db["users"]
        
#         # Check if user exists by userId first (already authenticated)
#         existing_user_by_id = await users.find_one({"userId": user_id})
        
#         if existing_user_by_id:
#             # Update user info (name, email might have changed)
#             await users.update_one(
#                 {"userId": user_id},
#                 {
#                     "$set": {
#                         "email": email,
#                         "name": name,
#                         "updatedAt": datetime.utcnow()
#                     }
#                 }
#             )
#             user = await users.find_one({"userId": user_id})
            
#             # Remove MongoDB _id and convert datetime
#             if "_id" in user:
#                 del user["_id"]
#             if "createdAt" in user and isinstance(user["createdAt"], datetime):
#                 user["createdAt"] = user["createdAt"].isoformat()
#             if "updatedAt" in user and isinstance(user["updatedAt"], datetime):
#                 user["updatedAt"] = user["updatedAt"].isoformat()
            
#             return AuthResponse(
#                 user=UserResponse(**user),
#                 token=auth_request.idToken
#             )
#         else:
#             # Check if email is whitelisted (exists in database)
#             existing_user_by_email = await users.find_one({"email": email})
            
#             if existing_user_by_email:
#                 # Email is whitelisted - update record with Firebase UID
#                 await users.update_one(
#                     {"email": email},
#                     {
#                         "$set": {
#                             "userId": user_id,
#                             "name": name,  # Update name from Google account
#                             "updatedAt": datetime.utcnow()
#                         }
#                     }
#                 )
#                 user = await users.find_one({"email": email})
                
#                 # Remove MongoDB _id and convert datetime
#                 if "_id" in user:
#                     del user["_id"]
#                 if "createdAt" in user and isinstance(user["createdAt"], datetime):
#                     user["createdAt"] = user["createdAt"].isoformat()
#                 if "updatedAt" in user and isinstance(user["updatedAt"], datetime):
#                     user["updatedAt"] = user["updatedAt"].isoformat()
                
#                 return AuthResponse(
#                     user=UserResponse(**user),
#                     token=auth_request.idToken
#                 )
#             else:
#                 # Email is NOT whitelisted - create viewer session instead
#                 logger.info(f"Non-whitelisted user {email} attempting login - creating viewer session")
                
#                 # Create viewer session with Google auth source
#                 session_data = ViewerSessionCreate(
#                     source="google_auth",
#                     agentId=None,
#                     utm_campaign=None,
#                     deviceInfo={
#                         "email": email,
#                         "name": name,
#                         "firebase_uid": user_id
#                     },
#                     geoInfo=None
#                 )
                
#                 session_doc = await create_viewer_session(session_data)
                
#                 # Calculate time remaining
#                 now = datetime.utcnow()
#                 expires_at = session_doc.get("expiresAt")
#                 if isinstance(expires_at, str):
#                     expires_at = datetime.fromisoformat(expires_at.replace('Z', '+00:00'))
#                 elif isinstance(expires_at, datetime):
#                     pass
#                 else:
#                     expires_at = now + timedelta(minutes=VIEWER_SESSION_TTL_MINUTES)
                
#                 time_remaining = int((expires_at - now).total_seconds())
#                 if time_remaining < 0:
#                     time_remaining = 0
                
#                 # Create user-like response for viewer (compatible with AuthResponse)
#                 viewer_user = UserResponse(
#                     userId=session_doc["sessionId"],
#                     email=email,  # Use actual email from Google
#                     name=name,  # Use actual name from Google
#                     role="viewer",
#                     assignedAgents=[],
#                     createdAt=session_doc.get("createdAt", now).isoformat() if isinstance(session_doc.get("createdAt"), datetime) else session_doc.get("createdAt", ""),
#                     updatedAt=session_doc.get("createdAt", now).isoformat() if isinstance(session_doc.get("createdAt"), datetime) else session_doc.get("createdAt", "")
#                 )
                
#                 # Return viewer session token instead of Firebase token
#                 return AuthResponse(
#                     user=viewer_user,
#                     token=session_doc["token"]  # Viewer session token
#                 )
        
#     except HTTPException:
#         raise
#     except ValueError as e:
#         raise HTTPException(status_code=401, detail=str(e))
#     except Exception as e:
#         logger.error(f"Authentication error: {str(e)}")
#         raise HTTPException(status_code=500, detail=f"Authentication failed: {str(e)}")

@app.post("/api/roles/auth/google", response_model=AuthResponse, tags=["Roles"])
async def authenticate_google(auth_request: GoogleAuthRequest):
    """
    Authenticate user with Google Sign-In token
    
    FIXED LOGIC:
    1. Whitelisted users → Return Firebase token
    2. Non-whitelisted users → Create/reuse viewer session
    3. Properly handles session expiry and extensions
    
    Args:
        auth_request: GoogleAuthRequest with Firebase ID token
        
    Returns:
        AuthResponse: User data and token (Firebase or viewer token)
    """
    try:
        # Verify Firebase token
        decoded_token = verify_id_token(auth_request.idToken)
        user_id = decoded_token.get("uid")
        email = decoded_token.get("email", "")
        name = decoded_token.get("name", email.split("@")[0] if email else "User")
        
        if not user_id:
            raise HTTPException(status_code=401, detail="Invalid token: no UID")
        
        if not email:
            raise HTTPException(status_code=401, detail="Invalid token: no email")
        
        if roles_db is None:
            raise HTTPException(status_code=500, detail="Roles database not initialized")
        
        users = roles_db["users"]
        
        logger.info(f"🔐 Authentication attempt: {email} (UID: {user_id})")
        
        # Check if user exists by userId (already authenticated before)
        existing_user = await users.find_one({"userId": user_id})
        
        if existing_user:
            logger.info(f"✅ WHITELISTED user (existing): {email}")
            
            # Update user info
            await users.update_one(
                {"userId": user_id},
                {
                    "$set": {
                        "email": email,
                        "name": name,
                        "updatedAt": datetime.utcnow()
                    }
                }
            )
            
            user = await users.find_one({"userId": user_id})
            
            # Clean up response
            if "_id" in user:
                del user["_id"]
            if "createdAt" in user and isinstance(user["createdAt"], datetime):
                user["createdAt"] = user["createdAt"].isoformat()
            if "updatedAt" in user and isinstance(user["updatedAt"], datetime):
                user["updatedAt"] = user["updatedAt"].isoformat()

            user["role"] = normalize_user_role(user.get("role"))

            # For whitelisted viewer accounts, ensure a fresh viewer session exists on login.
            if user.get("role") == "viewer":
                await create_viewer_session(
                    ViewerSessionCreate(
                        source="google_auth",
                        agentId=None,
                        utm_campaign=None,
                        deviceInfo={
                            "email": email,
                            "name": name,
                            "firebase_uid": user_id,
                            "authenticated_via": "google",
                        },
                        geoInfo=None,
                    )
                )
            
            return AuthResponse(
                user=UserResponse(**user),
                token=auth_request.idToken
            )
        
        # Check if email is whitelisted (first-time login)
        existing_user_by_email = await users.find_one({"email": email})
        
        if existing_user_by_email:
            logger.info(f"✅ WHITELISTED user (first login): {email}")
            
            # Update with Firebase UID
            await users.update_one(
                {"email": email},
                {
                    "$set": {
                        "userId": user_id,
                        "name": name,
                        "updatedAt": datetime.utcnow()
                    }
                }
            )
            
            user = await users.find_one({"email": email})
            
            # Clean up response
            if "_id" in user:
                del user["_id"]
            if "createdAt" in user and isinstance(user["createdAt"], datetime):
                user["createdAt"] = user["createdAt"].isoformat()
            if "updatedAt" in user and isinstance(user["updatedAt"], datetime):
                user["updatedAt"] = user["updatedAt"].isoformat()

            user["role"] = normalize_user_role(user.get("role"))

            # For whitelisted viewer accounts, ensure a fresh viewer session exists on login.
            if user.get("role") == "viewer":
                await create_viewer_session(
                    ViewerSessionCreate(
                        source="google_auth",
                        agentId=None,
                        utm_campaign=None,
                        deviceInfo={
                            "email": email,
                            "name": name,
                            "firebase_uid": user_id,
                            "authenticated_via": "google",
                        },
                        geoInfo=None,
                    )
                )
            
            return AuthResponse(
                user=UserResponse(**user),
                token=auth_request.idToken
            )
                    # NOT WHITELISTED - Handle as viewer
        logger.info(f"⚠️ NON-WHITELISTED user: {email} - handling as viewer")

        # Let create_viewer_session handle both creation and safe reuse of unexpired sessions
        # It will automatically rotate token if reusing
        session_doc = await create_viewer_session(
            ViewerSessionCreate(
                source="google_auth",
                agentId=None,
                utm_campaign=None,
                deviceInfo={
                    "email": email,
                    "name": name,
                    "firebase_uid": user_id,
                    "authenticated_via": "google"
                },
                geoInfo=None
            )
        )

        # Create viewer-compatible user response
        viewer_user = UserResponse(
            userId=session_doc["sessionId"],
            email=email,
            name=name,
            role="viewer",
            assignedAgents=[],
            createdAt=session_doc.get("createdAt", ""),
            updatedAt=session_doc.get("updatedAt") or session_doc.get("createdAt", "")
        )

        logger.info(f"✅ Viewer authenticated successfully: session {session_doc['sessionId']}")

        return AuthResponse(
            user=viewer_user,
            token=session_doc["token"]  # Always the plain, current token
        )
            

    except HTTPException:
        raise
    except ValueError as e:
        logger.error(f"Firebase validation error: {str(e)}")
        raise HTTPException(status_code=401, detail=f"Invalid token: {str(e)}")
    except Exception as e:
        logger.error(f"Authentication error: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Authentication failed: {str(e)}")

@app.get("/api/roles/users/me", response_model=UserResponse, tags=["Roles"])
async def get_current_user_info(current_user: dict = Depends(get_current_user)):
    """
    Get current authenticated user information
    
    Returns:
        UserResponse: Current user data
    """
    return UserResponse(**current_user)

@app.get("/api/roles/users", response_model=List[UserResponse], tags=["Roles"])
async def list_users(
    current_user: dict = Depends(require_role(["developer", "sales"]))
):
    """
    List all users (Developer/Admin only)
    
    Returns:
        List[UserResponse]: All users in the system
    """
    try:
        if roles_db is None:
            raise HTTPException(status_code=500, detail="Roles database not initialized")
        
        users = roles_db["users"]
        cursor = users.find({}).sort("createdAt", -1)
        users_list = await cursor.to_list(length=None)
        
        result = []
        for user in users_list:
            if "_id" in user:
                del user["_id"]
            if "createdAt" in user and isinstance(user["createdAt"], datetime):
                user["createdAt"] = user["createdAt"].isoformat()
            if "updatedAt" in user and isinstance(user["updatedAt"], datetime):
                user["updatedAt"] = user["updatedAt"].isoformat()
            result.append(UserResponse(**user))
        
        return result
        
    except Exception as e:
        logger.error(f"Error listing users: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to list users: {str(e)}")


@app.get("/api/roles/users/{userId}", response_model=UserResponse, tags=["Roles"])
async def get_user(
    userId: str,
    current_user: dict = Depends(require_role(["developer", "sales"]))
):
    """
    Get specific user by userId (Developer/Admin only)
    
    Args:
        userId: Firebase UID of the user
        
    Returns:
        UserResponse: User data
    """
    try:
        if roles_db is None:
            raise HTTPException(status_code=500, detail="Roles database not initialized")
        
        users = roles_db["users"]
        user = await users.find_one({"userId": userId})
        
        if not user:
            raise HTTPException(status_code=404, detail="User not found")
        
        if "_id" in user:
            del user["_id"]
        if "createdAt" in user and isinstance(user["createdAt"], datetime):
            user["createdAt"] = user["createdAt"].isoformat()
        if "updatedAt" in user and isinstance(user["updatedAt"], datetime):
            user["updatedAt"] = user["updatedAt"].isoformat()
        
        return UserResponse(**user)
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting user: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to get user: {str(e)}")

@app.post("/api/roles/users", response_model=UserResponse, tags=["Roles"])
async def create_user(
    user_data: UserCreate,
    current_user: dict = Depends(require_role(["developer", "sales"]))
):
    """
    Create new user (whitelist email) (Developer/Sales only)
    
    Creates a whitelist entry with email and role. User record is created with userId: null.
    When the user authenticates with Google Sign-In, their Firebase UID will be added to the record.
    
    This endpoint serves as a whitelist mechanism - users must be added here before they can authenticate.
    
    Args:
        user_data: UserCreate with user information (email, role)
        
    Returns:
        UserResponse: Created user data (with userId: null until authentication)
        
    Note:
        - Multiple users can have userId: null (sparse index allows this)
        - Once user authenticates, userId is updated with their Firebase UID
        - Email must be unique across all users
    """
    try:
        # Validate role assignment
        current_role = current_user.get("role", "user")
        if user_data.role in ["developer", "sales"] and current_role != "developer":
            raise HTTPException(
                status_code=403,
                detail="Only developers can assign developer or sales roles"
            )
        
        if roles_db is None:
            raise HTTPException(status_code=500, detail="Roles database not initialized")
        
        users = roles_db["users"]
        
        # Check if email already exists
        existing = await users.find_one({"email": user_data.email})
        if existing:
            raise HTTPException(status_code=400, detail="User with this email already exists")
        
        # Generate name from email if not provided
        name = user_data.name
        if not name:
            email_prefix = user_data.email.split("@")[0]
            # Convert email prefix to a readable name
            name = email_prefix.replace(".", " ").replace("_", " ").replace("-", " ")
            # Capitalize first letter of each word
            name = " ".join(word.capitalize() for word in name.split())
        
        # Create user record without userId (will be added when they authenticate)
        user_doc = {
            "userId": None,  # Will be set when user authenticates with Google
            "email": user_data.email,
            "name": name,
            "role": user_data.role,
            "assignedAgents": user_data.assignedAgents or [],
            "createdAt": datetime.utcnow(),
            "updatedAt": datetime.utcnow()
        }
        
        # Debug: Check index before insert
        try:
            indexes = await users.list_indexes().to_list(length=None)
            for idx in indexes:
                if "userId" in str(idx.get("key", {})):
                    logger.info(f"userId index check: name={idx.get('name')}, sparse={idx.get('sparse', False)}, unique={idx.get('unique', False)}")
        except Exception as idx_check_err:
            logger.warning(f"Could not check indexes: {idx_check_err}")
        
        # Debug: Count existing null users
        try:
            null_count = await users.count_documents({"userId": None})
            logger.info(f"Existing users with userId: null = {null_count}")
        except Exception as count_err:
            logger.warning(f"Could not count null users: {count_err}")
        
        try:
            await users.insert_one(user_doc)
        except Exception as insert_err:
            error_str = str(insert_err)
            logger.error(f"Insert failed: {error_str}")
            
            # If it's a duplicate key error on userId, provide detailed info
            if "E11000" in error_str and "userId" in error_str:
                # Re-check index one more time
                try:
                    indexes = await users.list_indexes().to_list(length=None)
                    for idx in indexes:
                        if "userId" in str(idx.get("key", {})):
                            logger.error(f"CRITICAL: userId index is sparse={idx.get('sparse', False)}, unique={idx.get('unique', False)}")
                            logger.error(f"Full index definition: {idx}")
                    
                    null_users = await users.find({"userId": None}).limit(5).to_list(length=5)
                    logger.error(f"Existing null users count: {len(null_users)}")
                    for u in null_users:
                        logger.error(f"  - {u.get('email')} (userId: {u.get('userId')})")
                except:
                    pass
                
                raise HTTPException(
                    status_code=500,
                    detail=f"Duplicate key error on userId. Index may not be sparse. Error: {error_str}. Please run: python mongo.py fix-index (with server stopped)"
                )
            raise
        
        # Remove MongoDB _id and convert datetime for response
        if "_id" in user_doc:
            del user_doc["_id"]
        if "createdAt" in user_doc and isinstance(user_doc["createdAt"], datetime):
            user_doc["createdAt"] = user_doc["createdAt"].isoformat()
        if "updatedAt" in user_doc and isinstance(user_doc["updatedAt"], datetime):
            user_doc["updatedAt"] = user_doc["updatedAt"].isoformat()
        
        return UserResponse(**user_doc)
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error creating user: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to create user: {str(e)}")

@app.put("/api/roles/users/{identifier}", response_model=UserResponse, tags=["Roles"])
async def update_user(
    identifier: str,
    user_update: UserUpdate,
    current_user: dict = Depends(require_role(["developer", "sales"]))
):
    """
    Update user (role, assignedAgents, etc.) (Developer/Admin only)
    Can update by userId (Firebase UID) or email address
    
    Args:
        identifier: Firebase UID or email address of the user to update
        user_update: UserUpdate with fields to update
        
    Returns:
        UserResponse: Updated user data
    """
    try:
        # Validate role assignment
        current_role = current_user.get("role", "user")
        if user_update.role:
            if user_update.role in ["developer", "sales"] and current_role != "developer":
                raise HTTPException(
                    status_code=403,
                    detail="Only developers can assign developer or sales roles"
                )
        
        if roles_db is None:
            raise HTTPException(status_code=500, detail="Roles database not initialized")
        
        users = roles_db["users"]
        
        # Try to find user by userId first, then by email
        existing_user = await users.find_one({"userId": identifier})
        if not existing_user:
            # Try finding by email (for users that haven't authenticated yet)
            existing_user = await users.find_one({"email": identifier})
        
        if not existing_user:
            raise HTTPException(status_code=404, detail="User not found")
        
        # Build update fields
        update_fields = {}
        if user_update.name is not None:
            update_fields["name"] = user_update.name
        if user_update.role is not None:
            update_fields["role"] = user_update.role
        if user_update.assignedAgents is not None:
            update_fields["assignedAgents"] = user_update.assignedAgents
        
        if not update_fields:
            raise HTTPException(status_code=400, detail="No fields to update")
        
        # Determine query filter based on how we found the user
        if existing_user.get("userId") == identifier:
            query_filter = {"userId": identifier}
        else:
            query_filter = {"email": identifier}
        
        # Update user
        await users.update_one(
            query_filter,
            {
                "$set": update_fields,
                "$currentDate": {"updatedAt": True}
            }
        )
        
        # Fetch updated user using the same query
        updated_user = await users.find_one(query_filter)
        
        if "_id" in updated_user:
            del updated_user["_id"]
        if "createdAt" in updated_user and isinstance(updated_user["createdAt"], datetime):
            updated_user["createdAt"] = updated_user["createdAt"].isoformat()
        if "updatedAt" in updated_user and isinstance(updated_user["updatedAt"], datetime):
            updated_user["updatedAt"] = updated_user["updatedAt"].isoformat()
        
        return UserResponse(**updated_user)
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error updating user: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to update user: {str(e)}")

@app.delete("/api/roles/users/{identifier}", tags=["Roles"])
async def delete_user(
    identifier: str,
    current_user: dict = Depends(require_role(["developer"]))
):
    """
    Delete user (Developer only)
    Can delete by userId (Firebase UID) or email address
    
    Args:
        identifier: Firebase UID or email address of the user to delete
        
    Returns:
        dict: Success message
    """
    try:
        if roles_db is None:
            raise HTTPException(status_code=500, detail="Roles database not initialized")
        
        users = roles_db["users"]
        
        # Try to find user by userId first, then by email
        user = await users.find_one({"userId": identifier})
        query_filter = {"userId": identifier}
        
        if not user:
            # Try finding by email (for users that haven't authenticated yet)
            user = await users.find_one({"email": identifier})
            query_filter = {"email": identifier}
        
        if not user:
            raise HTTPException(status_code=404, detail="User not found")
        
        # Delete user
        result = await users.delete_one(query_filter)
        
        if result.deleted_count == 0:
            raise HTTPException(status_code=404, detail="User not found")
        
        return {"message": "User deleted successfully", "identifier": identifier}
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error deleting user: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to delete user: {str(e)}")

# ============================================================================
#  GEMINI AI TEXT GENERATION ENDPOINT (1 endpoint)
# ============================================================================
# --------------------------------------------------------=====DEBUG ENDPOINT=====--------------------------------------------------------
@app.post("/api/gemini-summary-debug")
async def debug_gemini_request(body: Dict[str, Any]):
    """
    Debug endpoint to see what's being sent to gemini-summary
    This helps troubleshoot 422 validation errors
    """
    logger.debug(f"Received body: {body}")
    logger.debug(f"Body type: {type(body)}")
    logger.debug(f"Keys: {body.keys() if isinstance(body, dict) else 'Not a dict'}")
    return {
        "received": body,
        "has_prompt": "prompt" in body if isinstance(body, dict) else False,
        "prompt_value": body.get("prompt", "NOT FOUND") if isinstance(body, dict) else "NOT A DICT"
    }
    ## Only to be used for debugging Purposes ---- delete when needed in production 
# --------------------------------------------------------=====DEBUG ENDPOINT ENDS=====--------------------------------------------------------
@app.post("/api/gemini-summary", response_model=None)
async def get_gemini_summary(request: GeminiSummaryRequest):
    """
    Generate text summary using Gemini AI
    
    Used by: TranscriptPage.tsx to summarize call transcripts
    
    Args:
        request: GeminiSummaryRequest with prompt text
        
    Returns:
        dict: Generated summary text
        
    Technical Details:
        - Model: gemini-2.0-flash-exp (fast text generation)
        - Optimized for: Quick summaries and text analysis
        - Max tokens: Default (model handles automatically)
        - Temperature: Default (balanced creativity)
    """
    try:
        # Validate prompt (Pydantic already validates, but double-check)
        if not request.prompt or len(request.prompt.strip()) == 0:
            raise HTTPException(
                status_code=400,
                detail="Prompt is required and cannot be empty"
            )
        
        logger.info(f"Generating summary for prompt length: {len(request.prompt)} characters")
        
        # Initialize Gemini generative model for text generation
        # Using gemini-2.0-flash-exp (or try gemini-1.5-flash if not available)
        try:
            model = genai.GenerativeModel('gemini-2.5-flash')
        except Exception:
            # Fallback to stable model if experimental not available
            model = genai.GenerativeModel('gemini-2.5-flash')
        
        # Generate content from prompt
        # Model automatically handles tokenization and generation
        response = model.generate_content(request.prompt)
        
        # Extract generated text from response
        # response.text contains the generated summary
        summary = response.text if hasattr(response, 'text') and response.text else "No summary generated."
        
        logger.info(f"Summary generated successfully, length: {len(summary)} characters")
        
        return {"summary": summary}
        
    except HTTPException:
        # Re-raise HTTP exceptions
        raise
    except Exception as e:
        logger.error(f"Error generating summary: {str(e)}")
        logger.error(f"Error type: {type(e).__name__}")
        # Handle Gemini API errors (rate limits, safety filters, etc.)
        raise HTTPException(
            status_code=500,
            detail=f"Failed to get summary from Gemini API: {str(e)}"
        )

# ============================================================================
# SECTION 10: SERVER RUNNER
# ============================================================================

if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        port=8031,
        host="0.0.0.0", 
        reload=True  # Enable for development, disable in production
    )

#uvicorn main:app --host 0.0.0.0 --port 8031 --reload --log-level debug
