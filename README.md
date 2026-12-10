# AuroraStay Policy Assistant

An internal proof-of-concept Retrieval Augmented Generation application
for AuroraStay Hotels.

## Purpose

The application helps hotel staff answer questions using AuroraStay's
approved booking, cancellation, property, refund, guest-conduct, and
accessibility policy documents.

## Architecture

- Streamlit staff interface
- Flask REST API
- Hybrid semantic and lexical retrieval
- FAISS vector database
- Hotel-policy embedding model
- OpenAI grounded answer generation
- Supporting policy chunks displayed with answers

## Repository structure

- `backend/` contains the Flask API, RAG functions, dependencies,
  Dockerfile, and serialized FAISS index.
- `frontend/` contains the Streamlit application, dependencies,
  and Dockerfile.

## Backend endpoints

- `GET /health`
- `POST /v1/relevant_chunks`
- `POST /v1/answer`
- `POST /v1/answer_with_relevant_chunks`

## Security

API credentials are supplied through environment variables and are not
stored in this repository.
