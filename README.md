# YT Chatbot

A personal hobby project — an AI-personality bot that participates in YouTube
live chat. When someone tags it by name in a livestream's chat, it sends
their message to an LLM (via Groq's API) and posts a short, in-character
reply back into the same live chat.

## How it works
- Uses the YouTube Data API v3 (`liveChatMessages.list` / `.insert`) to read
  and post chat messages, authenticated via OAuth as my own YouTube account
- Sends tagged messages to Groq's LLM API for a reply, with a short-term
  memory of the last few exchanges per person
- Only reads and replies to chat in streams I'm actively participating in —
  doesn't scrape, store, or repurpose YouTube data beyond that

## Stack
Python, Google API Python Client, Groq API

## Status
Personal use, actively developed.