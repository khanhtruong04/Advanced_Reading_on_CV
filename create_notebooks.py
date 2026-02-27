"""
Script to create Jupyter notebooks from Python scripts
"""

import json
import os
from pathlib import Path


def create_notebook_from_script(script_path, output_path, title):
    """Create a Jupyter notebook from a Python script"""

    # Read the script
    with open(script_path, "r") as f:
        script_content = f.read()

    # Split into logical sections based on comments
    sections = []
    current_section = {
        "type": "markdown",
        "content": f"# {title}\n\nThis notebook runs the preprocessing, training, or evaluation pipeline.",
    }
    sections.append(current_section)

    # Add imports and setup
    sections.append(
        {
            "type": "code",
            "content": """import os
import sys
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Set working directory
os.chdir('/home/phuocbui/Advanced_CV/project_bone_fracture_detection')
print(f"Working directory: {os.getcwd()}")""",
        }
    )

    # Add main content
    sections.append(
        {
            "type": "markdown",
            "content": "## Run the complete pipeline\n\nThe following cell runs the entire pipeline. You can also run the script directly using:\n```bash\npython "
            + str(script_path)
            + "\n```",
        }
    )

    # Add the main script execution
    sections.append(
        {"type": "code", "content": f"# Run the script\n!python {script_path}"}
    )

    # Alternative: embedded code
    sections.append(
        {
            "type": "markdown",
            "content": "## Alternative: Embedded Code\n\nYou can also run the code directly in the notebook:",
        }
    )

    sections.append({"type": "code", "content": script_content})

    # Create notebook structure
    notebook = {
        "cells": [],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "codemirror_mode": {"name": "ipython", "version": 3},
                "file_extension": ".py",
                "mimetype": "text/x-python",
                "name": "python",
                "nbconvert_exporter": "python",
                "pygments_lexer": "ipython3",
                "version": "3.8.0",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }

    # Convert sections to cells
    for section in sections:
        if section["type"] == "markdown":
            cell = {
                "cell_type": "markdown",
                "metadata": {},
                "source": section["content"].split("\n"),
            }
        else:
            cell = {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": section["content"].split("\n"),
            }
        notebook["cells"].append(cell)

    # Write notebook
    with open(output_path, "w") as f:
        json.dump(notebook, f, indent=1)

    print(f"Created notebook: {output_path}")


def main():
    notebooks_dir = Path("notebooks")
    scripts_dir = Path("scripts")

    # Create notebooks from scripts
    notebooks = [
        {
            "script": scripts_dir / "01_data_preprocessing.py",
            "output": notebooks_dir / "01_data_preprocessing.ipynb",
            "title": "Bone Fracture Detection - Data Preprocessing & Analysis",
        },
        {
            "script": scripts_dir / "02_model_training.py",
            "output": notebooks_dir / "02_model_training.ipynb",
            "title": "Bone Fracture Detection - Model Training",
        },
        {
            "script": scripts_dir / "03_evaluation_gradcam.py",
            "output": notebooks_dir / "03_evaluation_gradcam.ipynb",
            "title": "Bone Fracture Detection - Evaluation & Grad-CAM",
        },
    ]

    for nb in notebooks:
        create_notebook_from_script(nb["script"], nb["output"], nb["title"])

    print("\n" + "=" * 80)
    print("All notebooks created successfully!")
    print("=" * 80)


if __name__ == "__main__":
    main()
