# from intelliocr import IntelliOCR

# # Initialize (set use_gpu=False if you're on a basic laptop)
# app = IntelliOCR(use_gpu=True)

# # Process the image
# result = app.process_image("ocr1.jpeg")

# # Print the beautiful JSON output
# print(result)

from intelliocr.pipeline import IntelliOCR

app = IntelliOCR(use_gpu=False)

result = app.process_image("ocr1.jpeg")

print("\n📄 RAW TEXT:\n")
print(result["raw_text"])

print("\n✨ CORRECTED TEXT:\n")
print(result["corrected_text"])