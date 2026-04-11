from setuptools import setup, find_packages

setup(
    name="intelliocr",
    version="0.1.1",
    description="Advanced OCR using EasyOCR, TrOCR, and NLP correction",
    author="Sudhanva",
    packages=find_packages(),
    install_requires=[
        "torch",
        "torchvision",
        "transformers",
        "easyocr",
        "opencv-python",
        "Pillow",
        "pyspellchecker"
    ],
    entry_points={
        "console_scripts": [
            "intelliocr=intelliocr.cli:main",
            "smartocr=intelliocr.cli:main"
        ],
    },
    python_requires=">=3.8",
)