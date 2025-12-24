#!/bin/bash

# Build Frontend
echo "Building Frontend..."
cd frontend
npm install
npm run build
cd ..

# Install Backend Dependencies
echo "Installing Backend Dependencies..."
python3.9 -m pip install -r requirements.txt