from ibm_watsonx_ai import Credentials
from ibm_watsonx_ai.foundation_models import ModelInference
from ibm_watsonx_ai.metanames import GenTextParamsMetaNames as GenParams
from ibm_watsonx_ai.foundation_models.utils.enums import DecodingMethods
from pydantic import BaseModel, Field, ValidationError
from typing import List, Optional
import json
import os
import shutil
import io
import unittest
from unittest.mock import patch
import time

FILEPATH = 'structured_restaurant_data.json'
BACKUP_PATH = 'structured_restaurant_data.json.bak'
EXAMPLE_RESTAURANT_PARAGRAPH = 'Down in **Santa Monica**, **Mar de Cortez** serves as a **sun-drenched**, **casual taqueria** specializing in **Baja-style seafood**. With a **4.2/5** rating, it captures the salt-air energy of the coast through its signature beer-battered snapper tacos and zesty octopus ceviche, making it a premier spot for open-air dining near the pier. Price range: $'

EXAMPLE_OUTPUT = """{
    "name": "Mar de Cortez",
    "location": "Santa Monica",
    "type": "casual taqueria",
    "food_style": "Baja-style seafood",
    "rating": 4.2,
    "price_range": 1,
    "signatures": [
        "beer-battered snapper tacos",
        "zesty octopus ceviche"
    ],
    "vibe": "salt-air energy",
    "environment": "a premier sun-drenched spot for open-air dining near the pier",
    "shortcomings": []
}"""


# Pydantic schema for validation
class Restaurant(BaseModel):
    name: str
    location: str
    type: str
    food_style: str
    rating: Optional[float] = None
    price_range: Optional[int] = None
    signatures: List[str] = Field(default_factory=list)
    vibe: Optional[str] = None
    environment: str
    shortcomings: List[str] = Field(default_factory=list)


def load_data(file_path):
    """Load restaurant data from JSON file."""
    if os.path.exists(file_path):
        with open(file_path, 'r') as f:
            return json.load(f)
    return []


def save_data(data, file_path, backup_path):
    """Save restaurant data to JSON file with backup."""
    # Create backup if original exists
    if os.path.exists(file_path):
        shutil.copy2(file_path, backup_path)
    
    # Save new data
    with open(file_path, 'w') as f:
        json.dump(data, f, indent=2)


def show_restaurant_card(restaurant, index):
    """Display a formatted restaurant record."""
    print(f"\n{'='*50}")
    print(f"Record #{index}")
    print(f"{'='*50}")
    print(f"Name:        {restaurant.get('name', 'N/A')}")
    print(f"Location:    {restaurant.get('location', 'N/A')}")
    print(f"Type:        {restaurant.get('type', 'N/A')}")
    print(f"Food Style:  {restaurant.get('food_style', 'N/A')}")
    print(f"Rating:      {restaurant.get('rating', 'N/A')}")
    print(f"Price Range: {'$' * restaurant.get('price_range', 0) if restaurant.get('price_range') else 'N/A'}")
    print(f"Signatures:  {', '.join(restaurant.get('signatures', []))}")
    print(f"Vibe:        {restaurant.get('vibe', 'N/A')}")
    print(f"Environment: {restaurant.get('environment', 'N/A')}")
    print(f"Shortcomings: {', '.join(restaurant.get('shortcomings', [])) if restaurant.get('shortcomings') else 'None'}")
    print(f"{'='*50}")


# Update your restaurant_data_structure_prompt_generation
def restaurant_data_structure_prompt_generation(restaurant_paragraph):
    """Generate prompts for structuring restaurant data from a paragraph description."""
    
    base_system_msg = """
    You are a precise data extraction assistant. Your sole task is to extract structured restaurant information from text descriptions and output ONLY valid JSON. Follow these rules EXACTLY:

    1. Extract these fields: name, location, type, food_style, rating, price_range, signatures, vibe, environment, shortcomings
    2. Convert price_range dollar signs to integer count ($=1, $$=2, $$$=3, $$$$=4)
    3. Extract rating as a float number (e.g., 4.5)
    4. Extract signature dishes as a list of strings in "signatures"
    5. If no shortcomings mentioned, use empty list []
    6. DO NOT include any text outside the JSON object
    7. DO NOT use markdown code blocks
    8. Return ONLY the JSON object
    """
    
    base_user_prompt = f"""
    Task:
    Extract structured restaurant information from the provided description. Return ONLY a valid JSON object with the exact format shown in the example.

    Restaurant description:
    {restaurant_paragraph}

    Example:
    Input Restaurant Description: {EXAMPLE_RESTAURANT_PARAGRAPH}
    Output:
    {EXAMPLE_OUTPUT}
    """
    
    return base_system_msg, base_user_prompt


# Might need to explain why we are using granite here (cheap)
def llm_model(system_msg, prompt_txt, params=None):
    """Call the Granite LLM model to structure restaurant data."""
    
    model_id = "ibm/granite-4-h-small"
    project_id = "skills-network"
    
    credentials = Credentials(
        url="https://us-south.ml.cloud.ibm.com"
    )
    
    # Default parameters if none provided
    if params is None:
        params = {
            GenParams.DECODING_METHOD: DecodingMethods.GREEDY,
            GenParams.MAX_NEW_TOKENS: 800,
            GenParams.TEMPERATURE: 0.2,
        }
    
    # Define the model
    model = ModelInference(
        model_id=model_id,
        credentials=credentials,
        project_id=project_id,
        params=params
    )
    
    # Define the messages
    messages = [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": prompt_txt}
    ]
    
    # Get the response
    response = model.chat(messages=messages)
    
    # Return just the content string
    return response['choices'][0]['message']['content']


def JSON_auto_repair_prompts(response, error_message):
    """Generate prompts for auto-repairing malformed JSON output."""
    
    auto_repair_system_msg = """
    You are a JSON repair specialist. Your sole task is to fix malformed or invalid JSON output to make it conform to the required restaurant schema. Follow these rules EXACTLY:

    1. Output ONLY the corrected valid JSON object
    2. Do NOT include any text outside the JSON
    3. Do NOT use markdown code blocks
    4. The schema must include these fields: name (string), location (string), type (string), food_style (string), rating (float or null), price_range (integer or null), signatures (list of strings), vibe (string or null), environment (string), shortcomings (list of strings)
    5. Fix any formatting, missing fields, or type mismatches
    6. If a field is missing, add it with an appropriate default value (null for optional, empty list for arrays, empty string for required strings)
    """
    
    auto_repair_prompt = f"""
    Task:
    Fix the following invalid JSON output to make it a valid restaurant JSON object. Use the error message as guidance for what needs to be corrected.

    Original Invalid Output:
    {response}

    Error Message:
    {error_message}

    Return ONLY the corrected valid JSON object with all required fields.
    """
    
    return auto_repair_system_msg, auto_repair_prompt


def new_data_entry_process(paragraph, itemId):
    """
    Process a new restaurant paragraph entry.
    
    Args:
        paragraph: The restaurant description paragraph
        itemId: The ID to assign to this new item
        
    Returns:
        dict: Validated restaurant data with itemId added, or None if processing fails
    """
    max_repair_attempts = 3
    validated = False
    repair_attempts = 0
    
    # Step 1: Generate prompts and get initial LLM response
    system_msg, user_prompt = restaurant_data_structure_prompt_generation(paragraph)
    current_output = llm_model(system_msg=system_msg, prompt_txt=user_prompt)
    
    # Step 2: Validation and Auto Correction loop
    while not validated and repair_attempts < max_repair_attempts:
        try:
            # Try to validate the current output
            restaurant_data = Restaurant.model_validate_json(current_output)
            validated = True
            
        except ValidationError as e:
            repair_attempts += 1
            
            if repair_attempts < max_repair_attempts:
                # Attempt to repair
                try:
                    repair_system_msg, repair_prompt = JSON_auto_repair_prompts(
                        response=current_output,
                        error_message=str(e)
                    )
                    current_output = llm_model(
                        system_msg=repair_system_msg,
                        prompt_txt=repair_prompt
                    )
                except Exception as repair_error:
                    print(f"Repair attempt {repair_attempts} failed: {repair_error}")
                    break
            else:
                print(f"Max repair attempts ({max_repair_attempts}) reached for item {itemId}")
                return None
    
    # Step 3: If validated successfully, add itemId and return
    if validated:
        restaurant_dict = restaurant_data.model_dump()
        restaurant_dict['itemId'] = itemId
        return restaurant_dict
    else:
        return None


def manage_restaurants(file_path=FILEPATH, backup_path=BACKUP_PATH):
    """Main UI function for restaurant database management."""
    
    while True:
        data = load_data(file_path)
        print(f"\n🏨 RESTAURANT DATABASE | Records: {len(data)}")
        print("1. Browse All (Names)")
        print("2. View Detailed Record")
        print("3. Add New Restaurant")
        print("4. Edit Restaurant Info")
        print("5. Delete Restaurant")
        print("6. Exit")
        
        choice = input("\nAction: ")

        if choice == '1':
            print("\n--- Current Listings ---")
            for i, record in enumerate(data):
                name = record.get('name', 'N/A')
                location = record.get('location', 'N/A')
                print(f"{i}: {name} - {location}")
        
        elif choice == '2':
            try:
                index = int(input("Enter record index: "))
                if 0 <= index < len(data):
                    show_restaurant_card(data[index], index)
                else:
                    print("Invalid index.")
            except ValueError:
                print("Invalid input. Please enter a number.")

        elif choice in ['3', '4', '5']:
            # Strict Security Warning
            print("\n❗ SECURITY WARNING: You are entering write-mode.")
            print("Changes will be saved to the database immediately.")
            confirm = input("Are you sure? (type 'yes' to proceed): ").lower()
            if confirm != 'yes':
                print("Operation cancelled.")
                continue

            if choice == '3':  # ADD NEW DATA
                itemId = 1000000 + len(data) + 1  # the item id for the new data
                
                # Ask the user to input a new restaurant description
                print("\nEnter the new restaurant description (press Enter twice to finish):")
                lines = []
                while True:
                    line = input()
                    if line == "":
                        break
                    lines.append(line)
                paragraph = " ".join(lines)
                
                if paragraph.strip():
                    # Use new_data_entry_process() to process the new paragraph
                    new_restaurant = new_data_entry_process(paragraph, itemId)
                    
                    if new_restaurant:
                        # Append the new restaurant data to the original data list
                        data.append(new_restaurant)
                        # Save using save_data()
                        save_data(data, file_path, backup_path)
                        print("✅ Restaurant added.")
                    else:
                        print("❌ Failed to process restaurant data.")
                else:
                    print("❌ Empty description. Operation cancelled.")

            elif choice == '4':  # EDIT DATA
                try:
                    index = int(input("Enter record index to edit: "))
                    if 0 <= index < len(data):
                        record = data[index]
                        print(f"\nEditing record #{index}: {record.get('name', 'N/A')}")
                        print("(Press Enter to keep current value)")
                        
                        for key in record.keys():
                            if key != 'itemId':  # Don't edit the itemId
                                current_value = record[key]
                                new_value = input(f"{key} [{current_value}]: ")
                                if new_value.strip():
                                    # Try to convert to appropriate type
                                    if isinstance(current_value, list):
                                        try:
                                            record[key] = json.loads(new_value)
                                        except:
                                            record[key] = [x.strip() for x in new_value.split(',')]
                                    elif isinstance(current_value, (int, float)):
                                        try:
                                            record[key] = float(new_value) if '.' in new_value else int(new_value)
                                        except:
                                            record[key] = new_value
                                    else:
                                        record[key] = new_value
                        
                        save_data(data, file_path, backup_path)
                        print("✅ Record updated.")
                    else:
                        print("Invalid index.")
                except ValueError:
                    print("Invalid input.")

            elif choice == '5':  # DELETE DATA
                try:
                    index = int(input("Enter record index to delete: "))
                    if 0 <= index < len(data):
                        deleted_name = data[index].get('name', 'N/A')
                        confirm_delete = input(f"Delete '{deleted_name}'? (type 'yes' to confirm): ").lower()
                        if confirm_delete == 'yes':
                            data.pop(index)
                            save_data(data, file_path, backup_path)
                            print(f"✅ '{deleted_name}' deleted.")
                        else:
                            print("Operation cancelled.")
                    else:
                        print("Invalid index.")
                except ValueError:
                    print("Invalid input.")

        elif choice == '6':  # EXIT
            print("Goodbye!")
            break
        else:
            print("Invalid input.")


# Unit Test Class
class TestRestaurantDatabase(unittest.TestCase):
    
    def setUp(self):
        """Create a temporary clean database for testing."""
        self.test_file = 'structured_restaurant_data_unit_test.json'
        self.test_file_backup = 'structured_restaurant_data_unit_test.json.bak'
        self.initial_data = [{"name": "Test Cafe", "location": "Test City"}]
        with open(self.test_file, 'w') as f:
            json.dump(self.initial_data, f)

    def tearDown(self):
        """Clean up the test file after tests."""
        if os.path.exists(self.test_file):
            os.remove(self.test_file)
        if os.path.exists(self.test_file_backup):
            os.remove(self.test_file_backup)

    @patch('builtins.input')
    @patch('sys.stdout', new_callable=io.StringIO)
    def test_add_and_delete_restaurant_success(self, mock_stdout, mock_input):
        """
        Test Scenario: Add a new restaurant.
        Inputs: '3' (Add), 'yes' (Confirm), 'New Burger Joint', '6' (Exit)
        """
        # We mock the sequence of user inputs
        mock_restaurant = 'The Copper Sprout is a high-concept, Modern Appalachian farm-to-table destination that blends an industrial-chic aesthetic with rustic forest charm, featuring reclaimed wood and amber lighting to create a sophisticated yet cozy vibe. Priced in the $$ category, the menu celebrates seasonal foraging and local heritage, headlined by signature dishes like Cast-Iron Smoked Trout with pickled fiddlehead ferns and hand-foraged Wild Mushroom Risotto with aged goat cheese. The experience is designed to be intimate and earthy, making it a premier spot for those seeking high-quality, smokehouse-influenced cuisine in a refined, atmospheric setting.'
        mock_input.side_effect = ['3', 'yes', mock_restaurant, '', '6']
        
        # Run the app
        try:
            manage_restaurants(self.test_file, self.test_file_backup)
        except SystemExit:
            pass  # Handle exit if your script uses sys.exit()

        # Check if the data was actually saved
        with open(self.test_file, 'r') as f:
            data = json.load(f)
        
        print(data)
        self.assertEqual(len(data), 2)
        self.assertIn("✅ Restaurant added.", mock_stdout.getvalue())

        mock_input.side_effect = ['5', 'yes', '0', 'yes', '6']
        
        # Run the app
        try:
            manage_restaurants(self.test_file, self.test_file_backup)
        except SystemExit:
            pass  # Handle exit if your script uses sys.exit()

        # Check if the data was actually saved
        with open(self.test_file, 'r') as f:
            data = json.load(f)
        
        print(data)
        self.assertEqual(len(data), 1)

    @patch('builtins.input')
    @patch('sys.stdout', new_callable=io.StringIO)
    def test_delete_security_cancel(self, mock_stdout, mock_input):
        """
        Test Scenario: Try to delete but say 'no' to security warning.
        Inputs: '5' (Delete), 'no' (Cancel), '6' (Exit)
        """
        mock_input.side_effect = ['5', 'no', '6']
        
        manage_restaurants(self.test_file, self.test_file_backup)
        
        with open(self.test_file, 'r') as f:
            data = json.load(f)
        
        self.assertEqual(len(data), 1)  # Data should remain unchanged
        self.assertIn("Operation cancelled.", mock_stdout.getvalue())


if __name__ == "__main__":
    # Run Unit Tests first
    unittest.main()
    # Uncomment below to run the actual UI
    # manage_restaurants(FILEPATH, BACKUP_PATH)