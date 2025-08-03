import os
import pandas as pd
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_ibm import WatsonxEmbeddings # For IBM Granite embeddings
from langchain_community.vectorstores import FAISS
import ast  # For safe evaluation instead of eval()
import nltk # For text processing (e.g., lemmatization)
from nltk.stem import WordNetLemmatizer
import re # For regular expressions (to clean ingredients)

# --- 1. Load Environment Variables ---
load_dotenv()

# Get IBM Cloud credentials from .env file
IBM_CLOUD_API_KEY = os.getenv("IBM_CLOUD_API_KEY")
WATSONX_AI_ENDPOINT = os.getenv("WATSONX_AI_ENDPOINT")
GRANITE_MODEL_ID = os.getenv("GRANITE_MODEL_ID")
WATSONX_PROJECT_ID = os.getenv("WATSONX_PROJECT_ID") # IMPORTANT: Get this from your Watsonx.ai project settings

if not all([IBM_CLOUD_API_KEY, WATSONX_AI_ENDPOINT, GRANITE_MODEL_ID, WATSONX_PROJECT_ID]):
    print("Error: Make sure all IBM Cloud credentials and project ID are set in your .env file.")
    print("Required variables: IBM_CLOUD_API_KEY, WATSONX_AI_ENDPOINT, GRANITE_MODEL_ID, WATSONX_PROJECT_ID")
    exit(1)

# --- 2. Initialize NLTK Lemmatizer ---
try:
    # Download required NLTK data if not already present
    nltk.download('wordnet', quiet=True)
    nltk.download('punkt', quiet=True)
    lemmatizer = WordNetLemmatizer()
except Exception as e:
    print(f"Warning: Could not initialize NLTK lemmatizer: {e}")
    print("Continuing without lemmatization...")
    lemmatizer = None

def normalize_ingredient(ingredient_text):
    """Cleans and normalizes an ingredient string."""
    if not ingredient_text or not isinstance(ingredient_text, str):
        return ""
    
    ingredient_text = ingredient_text.lower()
    # Remove quantities, units, and descriptors (e.g., "2 cups", "chopped", "fresh")
    ingredient_text = re.sub(r'\d+\s*(cup|cups|oz|ounce|ounces|g|gram|grams|ml|milliliter|tablespoon|teaspoon|tbsp|tsp|pound|lb|large|small|medium|fresh|chopped|diced|sliced|minced|clove|sprig|leaves|stalk|can|cans|package|pkg|pinch|dash|handful|piece|pieces|fillet|whole|boneless|skinless|dry|dried|liquid|powdered|ground|a lot of|a little of|about)\w*', '', ingredient_text)
    ingredient_text = re.sub(r'\(.*?\)', '', ingredient_text) # Remove text in parentheses
    ingredient_text = re.sub(r'[^\w\s]', '', ingredient_text) # Remove punctuation
    ingredient_text = ingredient_text.strip()
    
    # Lemmatize (e.g., "tomatoes" -> "tomato") if lemmatizer is available
    if lemmatizer:
        words = ingredient_text.split()
        lemmas = [lemmatizer.lemmatize(word) for word in words if word]
        return ' '.join(lemmas)
    else:
        return ingredient_text

def safe_parse_ingredients(ingredients_raw):
    """Safely parse ingredients string, handling various formats."""
    normalized_ingredients_list = []
    
    if not ingredients_raw or not isinstance(ingredients_raw, str):
        return normalized_ingredients_list
    
    # Try to parse as a Python list representation
    if ingredients_raw.startswith('[') and ingredients_raw.endswith(']'):
        try:
            # Use ast.literal_eval for safe evaluation instead of eval()
            ingredients_parsed = ast.literal_eval(ingredients_raw)
            if isinstance(ingredients_parsed, list):
                for ing in ingredients_parsed:
                    if isinstance(ing, str):
                        normalized = normalize_ingredient(ing)
                        if normalized and len(normalized) > 1:
                            normalized_ingredients_list.append(normalized)
            return normalized_ingredients_list
        except (ValueError, SyntaxError) as e:
            print(f"Warning: Could not parse ingredients list: {e}")
            # Fallback to comma-separated parsing
    
    # Parse as comma-separated string
    for ing in ingredients_raw.split(','):
        normalized = normalize_ingredient(ing.strip())
        if normalized and len(normalized) > 1:
            normalized_ingredients_list.append(normalized)
    
    return normalized_ingredients_list

# --- 3. Load and Preprocess Your Recipe Data ---
print("Loading and preprocessing recipe data...")
try:
    # Check if data directory exists
    if not os.path.exists('data'):
        print("Error: 'data' directory not found. Creating it now...")
        os.makedirs('data', exist_ok=True)
        print("Please place your 'All_Recipe_Web_Scraping_Dataset.csv' file in the 'data/' directory.")
        exit(1)
    
    # Try to load the CSV file
    csv_path = 'data/All_Recipe_Web_Scraping_Dataset.csv'
    if not os.path.exists(csv_path):
        print(f"Error: '{csv_path}' not found.")
        print("Please ensure your recipe dataset CSV file is placed in the 'data/' directory.")
        exit(1)
    
    df = pd.read_csv(csv_path)
    print(f"Loaded dataset with {len(df)} rows and columns: {list(df.columns)}")
    
except FileNotFoundError:
    print("Error: 'All_Recipe_Web_Scraping_Dataset.csv' not found. Make sure it's in a 'data/' directory.")
    exit(1)
except Exception as e:
    print(f"Error loading CSV file: {e}")
    exit(1)

documents = []
# Adjust column names based on your actual CSV's structure
# Common column names might be 'Recipe Name', 'Ingredients', 'Instructions'
# YOU MUST VERIFY THESE COLUMN NAMES IN YOUR CSV!
RECIPE_NAME_COL = 'RecipeName' # Example - CHECK YOUR CSV HEADER
INGREDIENTS_COL = 'RecipeIngredientParts' # Example - CHECK YOUR CSV HEADER
INSTRUCTIONS_COL = 'RecipeInstructions' # Example - CHECK YOUR CSV HEADER

# Validate column names exist
missing_columns = []
for col in [RECIPE_NAME_COL, INGREDIENTS_COL, INSTRUCTIONS_COL]:
    if col not in df.columns:
        missing_columns.append(col)

if missing_columns:
    print(f"Error: The following required columns are missing from your CSV: {missing_columns}")
    print(f"Available columns: {list(df.columns)}")
    print("Please update the column names in the script to match your CSV structure.")
    exit(1)

# Drop rows where essential columns are missing
initial_count = len(df)
df.dropna(subset=[RECIPE_NAME_COL, INGREDIENTS_COL, INSTRUCTIONS_COL], inplace=True)
final_count = len(df)
print(f"Dropped {initial_count - final_count} rows with missing essential data. Processing {final_count} recipes.")

for index, row in df.iterrows():
    try:
        recipe_name = str(row[RECIPE_NAME_COL]) if pd.notna(row[RECIPE_NAME_COL]) else "Unknown Recipe"
        ingredients_raw = str(row[INGREDIENTS_COL]) if pd.notna(row[INGREDIENTS_COL]) else ""
        instructions = str(row[INSTRUCTIONS_COL]) if pd.notna(row[INSTRUCTIONS_COL]) else ""

        # Normalize ingredients - this is a crucial step!
        normalized_ingredients_list = safe_parse_ingredients(ingredients_raw)

        # Filter out empty or very short normalized ingredients
        normalized_ingredients_list = [ing for ing in normalized_ingredients_list if len(ing) > 1]

        # Skip recipes with no valid ingredients
        if not normalized_ingredients_list:
            continue

        # Create the content for embedding
        # This is the text that the embedding model will process
        content = f"Title: {recipe_name}\nIngredients: {', '.join(normalized_ingredients_list)}\nInstructions: {instructions}"

        # Create a LangChain Document object
        doc = Document(
            page_content=content,
            metadata={
                "title": recipe_name,
                "normalized_ingredients": normalized_ingredients_list, # Store normalized list for filtering
                "raw_ingredients": ingredients_raw,
                "instructions": instructions
                # Add other metadata like 'prep_time', 'cook_time', 'dietary_tags' if available
            }
        )
        documents.append(doc)
        
    except Exception as e:
        print(f"Warning: Error processing recipe at index {index}: {e}")
        continue

print(f"Processed {len(documents)} recipe documents successfully.")
if not documents:
    print("No documents were created. Check your CSV column names and data parsing logic.")
    exit(1)

# --- 4. Initialize IBM Granite Embedding Model ---
print("Initializing IBM Granite Embedding Model...")
try:
    embeddings_model = WatsonxEmbeddings(
        model_id=GRANITE_MODEL_ID,
        url=WATSONX_AI_ENDPOINT,
        apikey=IBM_CLOUD_API_KEY,
        project_id=WATSONX_PROJECT_ID
    )
    # Test connection (optional, but good for debugging)
    print("Testing embedding model connection...")
    _ = embeddings_model.embed_query("test embedding")
    print("IBM Granite Embedding Model initialized successfully.")
except Exception as e:
    print(f"Error initializing IBM Granite Embedding Model: {e}")
    print("Please check your IBM Cloud credentials, endpoint, model ID, and project ID.")
    print("Make sure your .env file contains all required variables.")
    exit(1)

# --- 5. Create the FAISS Vectorstore ---
print("Creating FAISS Vectorstore (this may take a while for large datasets)...")
try:
    vectorstore = FAISS.from_documents(
        documents=documents,
        embedding=embeddings_model
    )
    print("FAISS Vectorstore created successfully.")
except Exception as e:
    print(f"Error creating FAISS Vectorstore: {e}")
    print("This could be due to issues with the embedding model or data.")
    exit(1)

# --- 6. Save the FAISS Vectorstore Locally ---
FAISS_INDEX_DIR = "faiss_recipe_index"
print(f"Saving FAISS Vectorstore to ./{FAISS_INDEX_DIR} ...")
try:
    # Create directory if it doesn't exist
    os.makedirs(FAISS_INDEX_DIR, exist_ok=True)
    vectorstore.save_local(FAISS_INDEX_DIR)
    print(f"FAISS Vectorstore successfully saved to ./{FAISS_INDEX_DIR}")
    print("You can now zip the 'faiss_recipe_index' folder and upload it to IBM Cloud Object Storage.")
except Exception as e:
    print(f"Error saving FAISS Vectorstore: {e}")
    exit(1)

print("Vector database creation completed successfully!")