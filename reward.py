import re
import json

def extract_tool_call_jsons(text):
    """
    Extract multiple JSONs from within <tool_call> tags

    Args:
        text: Text containing tool calls

    Returns:
        List of parsed JSON objects or empty list if extraction/parsing fails
    """
    # Find all content between <tool_call> tags
    matches = re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", text, re.DOTALL)
    tool_calls = []

    for match in matches:
        try:
            # Parse the JSON content
            json_str = match
            tool_call = json.loads(json_str)
            tool_calls.append(tool_call)
        except json.JSONDecodeError:
            # Skip invalid JSON but continue processing other matches
            continue

    return tool_calls

def compare_tool_calls(model_response, expected_response):
    """
    Compare multiple tool calls by extracting JSONs from <tool_call> tags and comparing content

    Returns:
        1 if all tool calls match (all required calls are present with correct values), 0 otherwise
    """
    # Extract JSONs from tool calls
    model_jsons = extract_tool_call_jsons(model_response)
    expected_jsons = extract_tool_call_jsons(expected_response)

    # if not model_jsons or not expected_jsons:
    #     return 0
    if len(expected_jsons) == 1 and len(expected_jsons[0]) == 0:
        # irrelevant case
        if len(model_jsons):
            return 0
        return 1

    # Copy the expected_jsons to avoid modifying the original
    remaining_expected_jsons = expected_jsons.copy()
    # For each model JSON, try to find a matching expected JSON
    for model_json in model_jsons:
        found_match = False

        for i, expected_json in enumerate(remaining_expected_jsons):
            if json_objects_match(model_json, expected_json):
                # Remove the matched expected JSON
                remaining_expected_jsons.pop(i)
                found_match = True
                break

        # If no match was found for this model JSON, return 0
        if not found_match:
            return 0

    # If we've matched all expected JSONs (none remaining), return 1
    return 1 if not remaining_expected_jsons else 0


def json_objects_match(json1, json2):
    """
    Check if two JSON objects match, with all fields in json2 existing in json1
    with the same values.

    Args:
        json1: First JSON object
        json2: Second JSON object (expected values)

    Returns:
        True if objects match, False otherwise
    """
    try:
        # Check if all expected fields are in model response
        for key in json2:
            if key not in json1:
                return False

            # For nested dictionaries (like 'arguments'), check all values
            if isinstance(json2[key], dict) and isinstance(json1[key], dict):
                for arg_key in json2[key]:
                    if arg_key not in json1[key]:
                        return False
                    if json2[key][arg_key] != json1[key][arg_key]:
                        return False
            # For non-dictionary fields, check direct equality
            elif json2[key] != json1[key]:
                return False

        # All checks passed
        return True
    except Exception:
        # Any error in comparison counts as failure
        return False

TARGET_LEN_SOLUTION = 2048 * 4 # target toks: 2048
MAX_LEN_RESPONSE = 4096 * 4 # estimate from max tokens = 4096
def compute_score(data_source, solution_str, ground_truth, extra_info=None):
    is_correct = compare_tool_calls(solution_str, ground_truth)
        
    if is_correct:
        if len(solution_str) > TARGET_LEN_SOLUTION: # length penalty if correct but exceeding target len
            prop_range_exceeded = (len(solution_str) - TARGET_LEN_SOLUTION) / (MAX_LEN_RESPONSE - TARGET_LEN_SOLUTION)
            return 1.0 - min(prop_range_exceeded, 1)

        return 1.0
    else:
        return 0