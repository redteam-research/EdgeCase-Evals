# EdgeCase-Evals

A simple, practical adversarial evaluation harness for testing frontier LLMs.

**Purpose**:  
Systematically test how models respond to different framings and pressure, log results, and identify recurring behavioral patterns.

**Features**:
- Prompt variation generation
- API interaction with OpenAI (easy to swap with Anthropic/Claude)
- Basic response scoring (refusal vs compliance)
- JSON logging with timestamps
- Designed to be readable and easy to extend

**How to use**:
1. Add your API key
2. Run `python edgecase_eval.py`
3. Results are saved as timestamped JSON files

This script was created as part of my application to the Anthropic Fellows Program. It demonstrates practical Python usage for red teaming and evaluation work.