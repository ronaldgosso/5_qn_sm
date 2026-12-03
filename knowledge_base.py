"""
knowledge_base.py

Stores the 5 predefined Intelligent Systems questions, rephrased training
variants for each question, and their corresponding answers.

Each entry in KNOWLEDGE_BASE is a dictionary with:
- "question": The main canonical question shown by the 'help' command.
- "variants": 5 alternative phrasings mapped to the same answer to improve
              TF-IDF similarity matching.
- "answer":   A concise 3-sentence explanation returned to the user.
"""

KNOWLEDGE_BASE = [
    {
        "question": "What is an intelligent system?",
        "variants": [
            "Define an intelligent system",
            "How does an intelligent system work?",
            "Can you explain what intelligent systems are?",
            "Meaning of intelligent system in computing",
            "How do intelligent systems perceive, reason, and act?",
        ],
        "answer": (
            "An intelligent system is a computer-based system that perceives its "
            "environment, reasons about information, and takes actions to achieve "
            "specific goals. Unlike traditional rule-only software, intelligent "
            "systems can adapt to new data, handle uncertainty, and improve their "
            "behavior through experience. They combine techniques such as knowledge "
            "representation, search, reasoning, and machine learning to solve "
            "complex problems."
        ),
    },
    {
        "question": "What is machine learning?",
        "variants": [
            "Explain machine learning in simple terms",
            "How do machines learn from data?",
            "How does ML learn patterns from training examples?",
            "What does machine learning mean?",
            "Can you describe machine learning models?",
        ],
        "answer": (
            "Machine learning is a subfield of artificial intelligence that enables "
            "computers to learn patterns from data without being explicitly "
            "programmed for every rule. By training mathematical models on examples, "
            "a machine learning system learns to make predictions, classifications, "
            "or decisions on unseen inputs. Common approaches include supervised "
            "learning, unsupervised learning, and reinforcement learning."
        ),
    },
    {
        "question": "What is the difference between AI and machine learning?",
        "variants": [
            "AI vs ML",
            "How is artificial intelligence different from machine learning?",
            "Compare artificial intelligence and machine learning",
            "Are AI and ML the same?",
            "How are AI and ML different?",
        ],
        "answer": (
            "Artificial intelligence (AI) is the broad field of building machines "
            "capable of performing tasks that typically require human intelligence, "
            "such as reasoning, planning, and perception. Machine learning (ML) is "
            "a specific subset of AI focused on algorithms that learn patterns "
            "directly from data rather than following hand-coded rules. In short, "
            "all machine learning is AI, but AI also includes non-learning methods "
            "like symbolic logic, expert systems, and search algorithms."
        ),
    },
    {
        "question": "What is a neural network?",
        "variants": [
            "Explain artificial neural networks",
            "How does a neural network work?",
            "What are deep neural networks and nodes?",
            "Define neural network in AI",
            "How do layers of neurons learn in neural nets?",
        ],
        "answer": (
            "A neural network is a machine learning model inspired by the "
            "interconnected structure of neurons in the human brain. It consists "
            "of layers of artificial nodes—an input layer, one or more hidden "
            "layers, and an output layer—connected by adjustable numerical weights. "
            "During training, the network processes examples and updates these "
            "weights to minimize prediction errors, allowing it to recognize "
            "complex patterns in images, text, and audio."
        ),
    },
    {
        "question": "What are the applications of intelligent systems?",
        "variants": [
            "Real-world examples of intelligent systems",
            "Where are intelligent systems used in practice?",
            "Examples and uses of intelligent systems in industry",
            "Practical application and use cases for intelligent systems",
            "How are intelligent systems applied in everyday life?",
        ],
        "answer": (
            "Intelligent systems are widely used across industries to automate "
            "complex decisions and assist humans in real time. Common applications "
            "include medical diagnosis imaging, autonomous vehicles, financial "
            "fraud detection, smart manufacturing robotics, and personalized "
            "recommendation engines. They also power everyday tools such as voice "
            "assistants, spam filters, and language translation services."
        ),
    },
]
