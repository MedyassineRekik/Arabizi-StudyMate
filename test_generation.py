
from src.generation.response_generator import generate_response


# Test 1: Exam stress
result = generate_response(
    intent="exam_stress",
    emotion="stressed"
)

print("TEST 1")
print("Intent:", result["intent"])
print("Emotion:", result["emotion"])
print("Strategy:", result["strategy"])
print("Response:", result["response"])


# Test 2: Motivation
result = generate_response(
    intent="motivation",
    emotion="sad"
)

print("\nTEST 2")
print("Response:", result["response"])


# Test 3: Study planning
result = generate_response(
    intent="study_planning",
    emotion="happy"
)

print("\nTEST 3")
print("Response:", result["response"])


# Test 4: Unknown intent
result = generate_response(
    intent="unknown",
    emotion="neutral"
)

print("\nTEST 4")
print("Strategy:", result["strategy"])
print("Response:", result["response"])
