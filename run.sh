#!/bin/bash

# run.sh

# Check if Python 3 is installed
if ! command -v python3 &> /dev/null
then
    echo "Python 3 could not be found. Please install Python 3 and try again."
    exit 1
fi

# Set the path to the main Python script
MAIN_SCRIPT="src/main.py"

# Check if the main Python script exists
if [ ! -f "$MAIN_SCRIPT" ]; then
    echo "Error: $MAIN_SCRIPT not found."
    echo "Please make sure you're running this script from the project root directory."
    exit 1
fi

# Run the Python script with any arguments passed to this bash script
echo "Running $MAIN_SCRIPT..."
python3 "$MAIN_SCRIPT" "$@"

# Check if the Python script executed successfully
if [ $? -eq 0 ]; then
    echo "Machine Learning Pipeline executed successfully."
else
    echo "Script encountered an error. Please check the output above for details."
    exit 1
fi
