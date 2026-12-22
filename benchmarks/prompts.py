"""
Benchmark prompts: 4 categories x 10, interleaved so any prefix stays balanced.
Fixed before the first full run; do not tune them to the results.
"""

_CODING = [
    "Write a Python function that checks whether a string is a palindrome.",
    "Write an SQL query to find the second highest salary in an employees table.",
    "Implement binary search in C++ and explain its time complexity.",
    "Write a JavaScript function that debounces another function.",
    "Write a Python class for a stack with push, pop and peek methods.",
    "Explain what a race condition is and show a short example in Python.",
    "Write a bash script that counts the lines in every .txt file in a folder.",
    "Write a Python function that merges two sorted lists into one sorted list.",
    "What is the difference between a list and a tuple in Python?",
    "Write a regular expression that matches a date in YYYY-MM-DD format and explain it.",
]
_REASONING = [
    "A train travels 150 km in 2.5 hours. What is its average speed? Show your steps.",
    "If a shirt costs $40 after a 20% discount, what was the original price?",
    "Solve for x: 3x + 7 = 2x + 15. Explain each step.",
    "What is the probability of rolling a sum of 7 with two fair dice?",
    "Find the derivative of f(x) = 5x^3 - 4x^2 + 2x - 9.",
    "A rectangle has a perimeter of 30 cm and a width of 5 cm. What is its area?",
    "Anna is twice as old as Ben. In 5 years their ages will add up to 40. How old is Ben now?",
    "What is the sum of the first 50 positive integers? Explain how you got it.",
    "If 4 workers build a wall in 6 days, how long would 3 workers take?",
    "Convert the binary number 101101 to decimal and show your work.",
]
_KNOWLEDGE = [
    "Explain how vaccines help the immune system fight disease.",
    "What caused the fall of the Western Roman Empire?",
    "How does a refrigerator keep food cold?",
    "Explain the difference between weather and climate.",
    "What is inflation and how does it affect everyday life?",
    "Describe how plants turn sunlight into energy.",
    "Why is the sky blue during the day and red at sunset?",
    "What does the mitochondrion do in a cell?",
    "Explain how the internet delivers a web page to your computer.",
    "What were the main effects of the Industrial Revolution?",
]
_WRITING = [
    "Write a short, polite email asking a colleague to reschedule a meeting.",
    "Give me five tips for preparing for a job interview.",
    "Write a short story about a lighthouse keeper who finds a message in a bottle.",
    "Suggest a simple three-day workout plan for a beginner.",
    "Write a product description for a reusable water bottle.",
    "Give me a recipe for vegetable soup with step-by-step instructions.",
    "Write a poem about the first snow of winter.",
    "List the pros and cons of working from home.",
    "Write a thank-you note to a teacher.",
    "Plan a one-day trip to Paris for a first-time visitor.",
]

BENCHMARK_PROMPTS = [
    prompt for group in zip(_CODING, _REASONING, _KNOWLEDGE, _WRITING, strict=True) for prompt in group
]
