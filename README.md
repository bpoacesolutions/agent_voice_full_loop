# AI Voice Agent (End-to-End Pipeline with Robust TTS)

## Overview

This project implements a complete AI voice agent capable of:

* understanding spoken input
* retrieving relevant contextual memory
* generating intelligent responses
* replying with synthesized speech

The system runs entirely locally and demonstrates the core architecture behind modern voice assistants.

---

## Full Pipeline

```text
Speech input (microphone)
↓
Speech-to-text (transcription)
↓
Semantic memory retrieval
↓
Prompt construction (context + history)
↓
Language model response
↓
Text-to-speech (audio output)
```

---

## Components

### Speech-to-Text

* Whisper

Converts recorded audio into text.

---

### Memory System

* sentence-transformers
* scikit-learn

Includes:

* long-term memory (semantic retrieval using embeddings)
* short-term memory (conversation history)

---

### Language Model

* Ollama
* Llama 3

Generates responses based on:

* user input
* retrieved memory
* conversation history

---

### Text-to-Speech

* pyttsx3

Speech is generated locally.

To ensure stability across multiple interactions, TTS is executed in a **separate process** using Python multiprocessing.

---

## Key Engineering Challenges Solved

### 1. Whisper Dependency

* required FFmpeg installation
* enabled audio preprocessing and transcription

---

### 2. TTS Engine Instability

Initial issue:

* speech worked only once
* failed silently on subsequent calls

Solution:

* isolate TTS execution in a separate process
* avoid engine state conflicts

---

### 3. Multiprocessing on Windows

Issue:

* local functions cannot be pickled

Solution:

* define TTS worker function at top-level
* ensure compatibility with Windows spawn mode

---

## Installation

```bash
pip install openai-whisper sounddevice scipy sentence-transformers scikit-learn requests pyttsx3
```

Additional requirements:

* install FFmpeg
* install and run Ollama
* pull model:

```bash
ollama pull llama3
```

---

## Running the Agent

```bash
python main.py
```

Workflow:

1. Press ENTER to start recording
2. Speak into the microphone
3. Wait for transcription and response
4. Hear the agent reply

---

## Features

* voice interaction (input + output)
* semantic memory retrieval
* contextual conversation handling
* continuous interaction loop
* fully local execution

---

## Limitations

* fixed recording duration
* noticeable latency (STT + LLM + TTS)
* no streaming (batch processing only)
* basic memory system (in-memory list)

---

## Future Improvements

* real-time speech detection (no fixed recording window)
* streaming responses (reduce perceived latency)
* improved TTS quality
* persistent memory (database integration)
* tool usage (agent actions)

---

## Applications

* voice assistants
* AI companions
* automation tools
* conversational interfaces

---

## References

* Whisper
* Ollama
* sentence-transformers
* pyttsx3
* FFmpeg
