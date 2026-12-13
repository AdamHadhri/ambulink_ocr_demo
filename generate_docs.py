
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import arabic_reshaper
from bidi.algorithm import get_display

# Ground truth dictionary (used later in Step 4 to calculate exact accuracy)
GROUND_TRUTH = {
    "doc_french.jpg": {
        "company_name": "AMBULANCES RAPIDES DU SAHEL SARL",
        "tax_id": "1748920/A/M/000",
        "address": "42 Avenue Habib Bourguiba, 4000 Sousse"
    },
    "doc_arabic.jpg": {
        "company_name": "شركة الإسعاف السريع بالساحل",
        "tax_id": "1748920/A/M/000",
        "address": "42 شارع الحبيب بورقيبة، 4000 سوسة"
    }
}


def arabic_text(text):
    """Reshape and reorder Arabic text for Pillow without libraqm."""
    reshaped = arabic_reshaper.reshape(str(text))
    return get_display(reshaped)


def simulate_phone_photo(img_np):
    """Adds slight perspective tilt, shadow gradient, and sensor noise."""
    h, w = img_np.shape[:2]

    # 1. Slight rotation (-2.5 degrees)
    M = cv2.getRotationMatrix2D((w // 2, h // 2), -2.5, 0.96)
    img_np = cv2.warpAffine(
        img_np, M, (w, h), borderValue=(210, 210, 210)
    )

    # 2. Uneven lighting gradient
    gradient = np.tile(np.linspace(0.85, 1.05, w), (h, 1))

    for c in range(3):
        img_np[:, :, c] = np.clip(
            img_np[:, :, c] * gradient, 0, 255
        )

    # 3. Mild Gaussian blur
    img_np = cv2.GaussianBlur(img_np, (3, 3), 0)

    return img_np.astype(np.uint8)


def create_french_doc():
    img = Image.new("RGB", (900, 600), (248, 246, 240))
    draw = ImageDraw.Draw(img)

    try:
        font_title = ImageFont.truetype("arialbd.ttf", 26)
        font_body = ImageFont.truetype("arial.ttf", 20)
    except OSError:
        font_title = font_body = ImageFont.load_default()

    draw.rectangle(
        [30, 30, 870, 570],
        outline=(40, 40, 40),
        width=3
    )

    draw.text(
        (110, 60),
        "EXTRAIT DU REGISTRE NATIONAL DES ENTREPRISES",
        fill=(10, 30, 80),
        font=font_title
    )

    draw.line(
        [(50, 110), (850, 110)],
        fill=(100, 100, 100),
        width=2
    )

    lines = [
        ("Dénomination Sociale :", "AMBULANCES RAPIDES DU SAHEL SARL"),
        ("Matricule Fiscal :", "1748920/A/M/000"),
        ("Forme Juridique :", "Société à Responsabilité Limitée (SARL)"),
        ("Adresse du Siège :", "42 Avenue Habib Bourguiba, 4000 Sousse"),
        ("Date de Création :", "14/03/2022")
    ]

    y = 150

    for label, val in lines:
        draw.text(
            (60, y),
            label,
            fill=(80, 80, 80),
            font=font_body
        )

        draw.text(
            (310, y),
            val,
            fill=(0, 0, 0),
            font=font_title
        )

        y += 70

    final_img = simulate_phone_photo(np.array(img))

    cv2.imwrite(
        "doc_french.jpg",
        cv2.cvtColor(final_img, cv2.COLOR_RGB2BGR)
    )


def create_arabic_doc():
    img = Image.new("RGB", (900, 600), (248, 246, 240))
    draw = ImageDraw.Draw(img)

    try:
        font_title = ImageFont.truetype("arialbd.ttf", 28)
        font_body = ImageFont.truetype("arial.ttf", 22)
    except OSError:
        font_title = font_body = ImageFont.load_default()

    draw.rectangle(
        [30, 30, 870, 570],
        outline=(40, 40, 40),
        width=3
    )

    # Arabic document title
    draw.text(
        (260, 60),
        arabic_text("مضمون من السجل الوطني للمؤسسات"),
        fill=(10, 30, 80),
        font=font_title
    )

    draw.line(
        [(50, 110), (850, 110)],
        fill=(100, 100, 100),
        width=2
    )

    lines = [
        ("الإسم الإجتماعي :", "شركة الإسعاف السريع بالساحل"),
        ("المعرف الجبائي :", "1748920/A/M/000"),
        ("الشكل القانوني :", "شركة ذات مسؤولية محدودة"),
        ("عنوان المقر :", "42 شارع الحبيب بورقيبة، 4000 سوسة"),
        ("تاريخ التأسيس :", "2022/03/14")
    ]

    y = 150

    for label, val in lines:

        # Arabic label
        draw.text(
            (650, y),
            arabic_text(label),
            fill=(80, 80, 80),
            font=font_body
        )

        # Arabic value (numbers and Latin characters are handled by bidi)
        draw.text(
            (120, y),
            arabic_text(val),
            fill=(0, 0, 0),
            font=font_title
        )

        y += 70

    final_img = simulate_phone_photo(np.array(img))

    cv2.imwrite(
        "doc_arabic.jpg",
        cv2.cvtColor(final_img, cv2.COLOR_RGB2BGR)
    )


if __name__ == "__main__":
    create_french_doc()
    create_arabic_doc()

    print("Generated doc_french.jpg and doc_arabic.jpg successfully.")
