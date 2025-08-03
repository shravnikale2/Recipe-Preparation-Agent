# Recipe Vector Database Creator

This project creates a FAISS vector database from recipe data using IBM Watsonx.ai Granite embeddings. The vector database can be used for semantic search and recipe recommendation systems.

## Features

- **Secure ingredient parsing**: Uses `ast.literal_eval()` instead of unsafe `eval()`
- **Robust error handling**: Comprehensive validation and error recovery
- **NLTK integration**: Automatic lemmatization for better ingredient matching
- **Flexible data formats**: Handles both list-format and comma-separated ingredients
- **IBM Watsonx.ai integration**: Uses Granite embedding models for high-quality vectors

## Prerequisites

- Python 3.8 or higher
- IBM Cloud account with Watsonx.ai access
- Recipe dataset in CSV format

## Setup

1. **Clone and navigate to the project directory**
   ```bash
   cd /path/to/project
   ```

2. **Create and activate a virtual environment**
   ```bash
   python3 -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure environment variables**
   ```bash
   cp .env.template .env
   # Edit .env file with your IBM Cloud credentials
   ```

5. **Add your recipe dataset**
   - Place your CSV file in the `data/` directory
   - Name it `All_Recipe_Web_Scraping_Dataset.csv`
   - See `data/README.md` for expected format

## Environment Variables

Create a `.env` file with the following variables:

```env
IBM_CLOUD_API_KEY=your_ibm_cloud_api_key_here
WATSONX_AI_ENDPOINT=https://us-south.ml.cloud.ibm.com
GRANITE_MODEL_ID=your_granite_model_id_here
WATSONX_PROJECT_ID=your_project_id_here
```

### Getting IBM Cloud Credentials

1. **IBM Cloud API Key**: 
   - Go to IBM Cloud console → Manage → Access (IAM) → API Keys
   - Create a new API key

2. **Watsonx.ai Project ID**:
   - Open your Watsonx.ai project
   - Go to Project Settings → General → Project ID

3. **Granite Model ID**:
   - Common embedding models: `ibm/slate-125m-english-rtrvr`
   - Check Watsonx.ai documentation for available models

## Usage

Run the vector database creation script:

```bash
source venv/bin/activate  # Activate virtual environment
python3 create_vector_db.py
```

The script will:
1. Load and validate your recipe dataset
2. Clean and normalize ingredient names
3. Create embeddings using IBM Granite models
4. Build a FAISS vector index
5. Save the index to `faiss_recipe_index/` directory

## Dataset Format

Your CSV file should have these columns (adjust column names in script if different):

- `RecipeName`: Recipe title
- `RecipeIngredientParts`: Ingredients (list format or comma-separated)
- `RecipeInstructions`: Cooking instructions

Example:
```csv
RecipeName,RecipeIngredientParts,RecipeInstructions
"Chocolate Chip Cookies","['flour', 'sugar', 'butter', 'chocolate chips']","Mix and bake at 350°F"
```

## Output

The script generates:
- `faiss_recipe_index/`: Directory containing the FAISS vector database
  - `index.faiss`: The vector index file
  - `index.pkl`: Metadata and document store

## Troubleshooting

### Common Issues

1. **Missing dependencies**: Make sure all packages are installed in virtual environment
2. **CSV column names**: Update column name variables in script to match your data
3. **IBM credentials**: Verify all environment variables are set correctly
4. **Dataset format**: Check that ingredients are properly formatted

### Error Messages

- **"Module not found"**: Activate virtual environment and install requirements
- **"Column missing"**: Update column name constants in the script
- **"IBM credentials error"**: Check your `.env` file and IBM Cloud setup
- **"No documents created"**: Verify your CSV format and column names

## Security Notes

- Never commit your `.env` file to version control
- The script uses `ast.literal_eval()` for safe parsing instead of `eval()`
- All credentials are loaded from environment variables

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Test thoroughly
5. Submit a pull request

## License

This project is licensed under the MIT License.