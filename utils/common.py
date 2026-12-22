import re
import json
import os


def read_file(file_path):
    with open(file_path, "r") as file:
        content = file.read()
    return content

def extract_jsons(response):
    """
    Extracts all JSON objects from the given response string.

    Raises:
        ValueError: if a JSON block matches the pattern but cannot be parsed.
    """
    patterns = [
        r'<json>(.*?)</json>',
        r'```json(.*?)```',
    ]
    extracted_jsons = []

    for pattern in patterns:
        matches = re.findall(pattern, response, re.DOTALL)
        for match in matches:
            extracted_json = json.loads(match.strip())
            extracted_jsons.append(extracted_json)

    return extracted_jsons if extracted_jsons else None

def file_exist_and_not_empty(file_path):
    return os.path.exists(file_path) and os.path.getsize(file_path) > 0

def load_json_file(file_path):
    """
    Load a JSON file and return its contents as a dictionary.
    """
    with open(file_path, 'r') as file:
        return json.load(file)
