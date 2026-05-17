import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import json
import fitz  # PyMuPDF
import cv2
#import torch
from PIL import Image
from tqdm import tqdm
import numpy as np
import re
import logging
#from app import QwenVLLM, ensure_env_loaded
import base64
logging.getLogger('ppocr').setLevel(logging.ERROR)

# 初始化模型
# processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
# blip_model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")

#PDF_PATH = r"test.pdf"
IMAGE_DIR = "pages"
os.makedirs(IMAGE_DIR, exist_ok=True)

# 中心裁剪函数
def crop_center(image, scale=0.7):
    width, height = image.size
    new_w = int(width * scale)
    new_h = int(height * scale)
    left = (width - new_w) // 2
    top = (height - new_h) // 2
    return image.crop((left, top, left + new_w, top + new_h))

def crop_above_caption(box, image, save_path, margin=20, height=600):
    image_h, image_w = image.shape[:2]
    x_min = int(min(p[0] for p in box))
    y_min = int(min(p[1] for p in box))
    x_max = int(max(p[0] for p in box))

    crop_y2 = max(0, y_min - margin)
    crop_y1 = max(0, crop_y2 - height)
    crop_x1 = max(0, x_min - 50)
    crop_x2 = min(image_w, x_max + 200)

    crop = image[crop_y1:crop_y2, crop_x1:crop_x2]

    # 保存为 JPG 格式
    if save_path.endswith(".png"):
        save_path = save_path.replace(".png", ".jpg")

    cv2.imwrite(save_path, crop, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    print(f"🖼️ 截图保存：{save_path}")


def detect_table_contour(table_crop_img):
    import cv2
    import numpy as np

    gray = cv2.cvtColor(table_crop_img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    _, binary = cv2.threshold(blur, 180, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # 提取横线
    hor_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (40, 1))
    hor_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, hor_kernel)

    # 提取竖线
    ver_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 40))
    ver_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, ver_kernel)

    # 合并线条
    table_lines = cv2.addWeighted(hor_lines, 0.5, ver_lines, 0.5, 0.0)

    # 闭运算融合表格线
    kernel = np.ones((3, 3), np.uint8)
    table_lines = cv2.dilate(table_lines, kernel, iterations=2)

    # 查找轮廓
    contours, _ = cv2.findContours(table_lines, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    # 选面积最大的框
    max_cnt = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(max_cnt)
    return x, y, w, h


##########################################################################################

def crop_above_caption_auto(box, image, save_path, margin=20, mode="figure", max_search_height=1000, area_thresh=20000):
    import cv2
    import numpy as np

    image_h, image_w = image.shape[:2]
    x_min = int(min(p[0] for p in box))
    y_min = int(min(p[1] for p in box))
    x_max = int(max(p[0] for p in box))

    # ✅ 表格（图注在上，表格在下）：优先执行，直接 return
    if mode == "table":
        crop_x1 = max(0, x_min - 30)
        crop_x2 = min(image_w, x_max + 30)
        crop_y2 = max(0, y_min - 20)  # 图注上方一点
        crop_y1 = max(0, crop_y2 - 600)  # 固定高度 600

        crop = image[crop_y1:crop_y2, crop_x1:crop_x2]
        if save_path.endswith(".png"):
            save_path = save_path.replace(".png", ".jpg")
        cv2.imwrite(save_path, crop, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        print(f"✅ 表格（图注在下）固定高度截图完成：{save_path}")
        return

    # ✅ 图像类图注（mode == figure）：使用轮廓检测
    search_y2 = max(0, y_min - margin)
    search_y1 = max(0, search_y2 - max_search_height)
    search_crop = image[search_y1:search_y2, :]

    gray = cv2.cvtColor(search_crop, cv2.COLOR_BGR2GRAY)#灰度化
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)#高斯模糊
    edged = cv2.Canny(blurred, 50, 150)#提取可能的边缘
    contours, _ = cv2.findContours(edged.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)#提取所有封闭边缘区域（轮廓）
    if not contours:
        print("❌ 未检测到轮廓，fallback 使用固定高度截图")
        return crop_above_caption(box, image, save_path)

    # 挑选有效轮廓
    valid_boxes = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        area = w * h
        distance_to_caption = search_crop.shape[0] - (y + h)
        if distance_to_caption > 500:
            continue
        if area >= area_thresh and w > 80 and h > 80:
            valid_boxes.append((x, y, x + w, y + h))

    if not valid_boxes:
        print("⚠️ 没有有效轮廓，fallback")
        return crop_above_caption(box, image, save_path)

    # 合并轮廓范围
    x1 = max(0, x_min - 20)
    x2 = min(image_w, x_max + 20)
    y1 = min(b[1] for b in valid_boxes)
    y2 = max(b[3] for b in valid_boxes)

    crop_x1 = x1
    crop_x2 = x2
    crop_y1 = max(0, y1 + search_y1 - 30)
    crop_y2 = min(image_h, y2 + search_y1 + 30)

    crop = image[crop_y1:crop_y2, crop_x1:crop_x2]
    if save_path.endswith(".png"):
        save_path = save_path.replace(".png", ".jpg")
    cv2.imwrite(save_path, crop, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    print(f"🖼️ 图像轮廓截图完成：{save_path}")


#################################################################################

def extract_and_crop_by_caption(image_list, figure_captions, pdf_name, base_save_dir="figure_table_crops"):
    save_dir = os.path.join(base_save_dir, pdf_name)
    os.makedirs(save_dir, exist_ok=True)
    success_count = 0

    for idx, item in enumerate(figure_captions):
        page = item['page']
        image_path = item['image_path']
        box = item['box']

        image = cv2.imread(image_path)
        # 提取图注名用于命名（如 Figure3 / Table2）
        matched_text = item['matched_text']

        # 提取图注编号
        match = re.search(r'(figure|fig\.?|table)\s*(\d+)', matched_text.lower())
        if match:
            label = match.group(1).replace('fig.', 'figure').capitalize()  # "Figure" or "Table"
            number = match.group(2)
            name_str = f"{label}{number}"
        else:
            name_str = f"caption{idx + 1}"  # fallback
        label_lower = label.lower()
        mode = "figure" if "figure" in label_lower else "table"

        save_path = os.path.join(save_dir, f"page{page}_{name_str}.jpg")
        crop_above_caption_auto(box, image, save_path, mode=mode)

def is_possible_figure_caption(text):
    text = text.strip().lower()

    # 更严格的图注匹配（必须是以图号 + ":" 或 "." 开头）
    pattern = r"^(figure|fig\.?|table)\s*\d+\s*:\s+.*"

    # 排除典型正文引用句（包括对 table 的引用）
    common_reference_phrases = [
        "as shown in", "as illustrated in", "as described in", "refer to",
        "in figure", "see figure", "from figure", "figure shows", "figure illustrates",
        "in table", "see table", "table shows", "table illustrates", "as listed in table"
    ]
    if any(ref in text for ref in common_reference_phrases):
        return False

    return re.match(pattern, text) is not None


def search_figure_captions(image_list, pdf_path):
    import fitz
    figure_captions = []
    print("\n🔍 正在使用 PyMuPDF 高速提取原生图注 (彻底告别闪退!)...\n")

    try:
        doc = fitz.open(pdf_path)
        # 匹配你的图片渲染 DPI (200) 和 PDF 默认 DPI (72) 的比例
        scale = 200 / 72.0

        for page_id in range(len(doc)):
            page = doc.load_page(page_id)
            # 直接提取原生文本和坐标块
            blocks = page.get_text("dict")["blocks"]

            # 获取对应的已渲染图片路径
            image_path = image_list[page_id] if page_id < len(image_list) else ""

            for b in blocks:
                if b.get('type') == 0:  # 0 表示文本块
                    for l in b.get("lines", []):
                        # 将一整行的文本拼起来
                        line_text = "".join([s["text"] for s in l.get("spans", [])]).strip()

                        # 复用你原本完美的正则匹配逻辑
                        if is_possible_figure_caption(line_text):
                            # 提取原生坐标 [x0, y0, x1, y1]
                            x0, y0, x1, y1 = l["bbox"]

                            # 按 200DPI 放大坐标，并转换为你裁剪算法需要的 4 点坐标
                            box = [
                                [x0 * scale, y0 * scale],
                                [x1 * scale, y0 * scale],
                                [x1 * scale, y1 * scale],
                                [x0 * scale, y1 * scale]
                            ]

                            figure_captions.append({
                                "page": page_id + 1,
                                "matched_text": line_text,
                                "box": box,
                                "image_path": image_path
                            })
                            print(f"🧷 页 {page_id + 1} ➤ 找到原生图注：{line_text}")
    except Exception as e:
        print(f"PDF原生文字提取出错: {e}")

    if not figure_captions:
        print("❌ 没有检测到任何图注")

    return figure_captions

def render_pdf_pages(pdf_path, base_image_dir="pages"):
    pdf_name = os.path.splitext(os.path.basename(pdf_path))[0]
    image_dir = os.path.join(base_image_dir, pdf_name)
    os.makedirs(image_dir, exist_ok=True)
    existing_images = sorted([
        os.path.join(image_dir, f) for f in os.listdir(image_dir)
        if f.lower().endswith(".png") and f.startswith("page_")
    ], key=lambda x: int(os.path.splitext(os.path.basename(x))[0].split('_')[1]))
    if existing_images:
        print(f"✅ 发现已渲染图像，跳过 PDF 渲染：{image_dir}")
        return existing_images
    print(f"📄 渲染 PDF 页面为图像中：{pdf_path}")
    pdf = fitz.open(pdf_path)
    image_list = []
    for page_num in range(len(pdf)):
        page = pdf.load_page(page_num)
        pix = page.get_pixmap(dpi=200)
        image_path = os.path.join(image_dir, f"page_{page_num + 1}.png")
        pix.save(image_path)
        image_list.append(image_path)
    print(f"✅ 完成渲染，共 {len(image_list)} 页 → {image_dir}")
    return image_list


def get_figure_infos(pdf_path, pdf_name=None):
    if pdf_name is None:
        pdf_name = os.path.splitext(os.path.basename(pdf_path))[0]

    # 1. 渲染图像
    image_list = render_pdf_pages(pdf_path, IMAGE_DIR)

    # 2. 👉 调用新函数，直接传入 pdf_path 获取原生坐标
    infos = search_figure_captions(image_list, pdf_path)

    # 3. 完美复用你之前的裁剪算法
    extract_and_crop_by_caption(image_list, infos, pdf_name)

    return infos


# if __name__ == '__main__':
#     pdf_name = os.path.splitext(os.path.basename(PDF_PATH))[0]
#     image_list = render_pdf_pages(PDF_PATH, IMAGE_DIR)
#     figure_infos = search_figure_captions(image_list)
#     extract_and_crop_by_caption(image_list, figure_infos, pdf_name)
#
#     if figure_infos:
#         print(f"\n🎯 共找到 {len(figure_infos)} 个图注示例。")


