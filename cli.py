import argparse
import json
from intelliocr.pipeline import IntelliOCR


def main():
    parser = argparse.ArgumentParser(description="Smart OCR Tool")
    parser.add_argument("image", help="Path to image file")
    parser.add_argument("--json", action="store_true", help="Show full JSON output")
    parser.add_argument("--visualize", action="store_true")

    args = parser.parse_args()

    ocr = IntelliOCR(use_gpu=False)
    result = ocr.process_image(args.image)

    # If JSON flag → show full
    if args.json:
        print(json.dumps(result, indent=4))
    else:
        print("\n📄 RAW TEXT:\n")
        print(result["raw_text"])

        print("\n✨ CORRECTED TEXT:\n")
        print(result["corrected_text"])

        print(result["raw_text"].strip())
        print(result["corrected_text"].strip())

        
    if args.visualize:
        from intelliocr.visualizer import draw_boxes
        draw_boxes(args.image, result["regions"])
if __name__ == "__main__":
    main()