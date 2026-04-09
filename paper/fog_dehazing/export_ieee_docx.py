from __future__ import annotations

import re
from collections import OrderedDict
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION_START
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt


ROOT = Path(__file__).resolve().parent
SECTIONS = ROOT / "sections"
FIGURES = ROOT / "figures"
OUTPUT = ROOT / "fog_dehazing_ieee_10page.docx"

TITLE = (
    "Offline Transformer-Based Fog Removal for Autonomous Driving: "
    "A Controlled Study with Sequential Evaluation"
)
AUTHORS = (
    "Dharavath Rakesh, Govindu Pranav, Aluka Asmitha Reddy, Bantupally Bhaskar"
)
AFFILIATION = (
    "Department of CSE (Artificial Intelligence and Machine Learning), "
    "Sreyas Institute of Engineering and Technology, Hyderabad, India"
)

SECTION_FILES = [
    "introduction.tex",
    "related_work.tex",
    "method.tex",
    "experimental_setup.tex",
    "system_engineering.tex",
    "results.tex",
    "extended_analysis.tex",
    "ablation.tex",
    "limitations_future_work.tex",
    "conclusion.tex",
]

REF_ORDER = [
    "he2009dark",
    "cai2016dehazenet",
    "li2017aod",
    "li2019reside",
    "liu2019griddehazenet",
    "qin2019ffanet",
    "dong2020msbdn",
    "wu2021contrastive",
    "liu2021swin",
    "guo2022dehamer",
    "song2023vision",
]
CITE_NUM = {key: i + 1 for i, key in enumerate(REF_ORDER)}

LABEL_TEXT = {
    "sec:related": "Related Work",
    "sec:method": "Proposed Method",
    "sec:exp": "Experimental Setup",
    "sec:system": "Implementation Details",
    "sec:results": "Results",
    "sec:extended": "Extended Experimental Analysis",
    "sec:ablation": "Ablation Study",
    "sec:limitations": "Limitations and Future Work",
}

REFERENCES = [
    "[1] K. He, J. Sun, and X. Tang, “Single Image Haze Removal Using Dark Channel "
    "Prior,” in Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR), 2009, pp. 1956–1963.",
    "[2] B. Cai, X. Xu, D. Tao, C. Huang, and K. Jia, “DehazeNet: An End-to-End System "
    "for Single Image Haze Removal,” IEEE Trans. Image Process., vol. 25, no. 11, "
    "pp. 5187–5198, 2016.",
    "[3] B. Li, X. Peng, Z. Wang, J. Xu, and D. Feng, “AOD-Net: All-in-One Dehazing "
    "Network,” in Proc. IEEE Int. Conf. Comput. Vis. (ICCV), 2017, pp. 4770–4778.",
    "[4] B. Li et al., “Benchmarking Single-Image Dehazing and Beyond,” IEEE Trans. "
    "Image Process., vol. 28, no. 1, pp. 492–505, 2019.",
    "[5] X. Liu, Y. Ma, Z. Shi, and J. Chen, “GridDehazeNet: Attention-Based Multi-Scale "
    "Network for Image Dehazing,” in Proc. IEEE/CVF Int. Conf. Comput. Vis. (ICCV), 2019.",
    "[6] X. Qin, Z. Wang, Y. Bai, X. Xie, and H. Jia, “FFA-Net: Feature Fusion Attention "
    "Network for Single Image Dehazing,” arXiv:1911.07559, 2019.",
    "[7] H. Dong et al., “Multi-Scale Boosted Dehazing Network With Dense Feature Fusion,” "
    "in Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR), 2020, pp. 2157–2167.",
    "[8] H. Wu et al., “Contrastive Learning for Compact Single Image Dehazing,” in Proc. "
    "IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR), 2021, pp. 10551–10560.",
    "[9] Z. Liu et al., “Swin Transformer: Hierarchical Vision Transformer Using Shifted "
    "Windows,” in Proc. IEEE/CVF Int. Conf. Comput. Vis. (ICCV), 2021, pp. 10012–10022.",
    "[10] C.-L. Guo et al., “Image Dehazing Transformer With Transmission-Aware 3D Position "
    "Embedding,” in Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR), 2022, "
    "pp. 5812–5820.",
    "[11] Y. Song, Z. He, H. Qian, and X. Du, “Vision Transformers for Single Image "
    "Dehazing,” IEEE Trans. Image Process., vol. 32, pp. 1927–1941, 2023.",
]

FIGURE_CAPTIONS = {
    "system_architecture.png": (
        "System architecture of the proposed offline dehazing pipeline. The model "
        "processes hazy images or video frames through shallow feature extraction and "
        "a DehazeFormer-S restoration backbone, with L1 supervision during training "
        "and optional temporal blending during sequential inference."
    ),
    "dataset_usage.png": (
        "Roles of the two datasets used in the study. RESIDE-Indoor is used for "
        "supervised training and paired quantitative evaluation, while RTTS is used "
        "only for realism-oriented qualitative analysis and visibility statistics."
    ),
    "training_comparison.png": (
        "PSNR and SSIM across the three training schedules. Longer training "
        "consistently strengthens restoration quality under fixed settings."
    ),
    "reside_qualitative_grid.png": (
        "Representative qualitative comparisons on RESIDE. The 300-epoch model yields "
        "cleaner backgrounds, stronger local contrast, and better edge recovery."
    ),
    "rtts_before_after_grid.png": (
        "Before/after results on a real RTTS subset. The restored outputs show "
        "stronger contrast and clearer object boundaries without paired supervision."
    ),
    "rtts_quality_chart.png": (
        "Visibility-oriented summary on the RTTS subset. Both contrast and sharpness "
        "increase after restoration."
    ),
    "video_verification_grid.png": (
        "Verification frames from the sequential offline evaluation. The dehazed "
        "frames are visibly closer to the reference while remaining temporally coherent."
    ),
    "samplewise_psnr_progression.png": (
        "Sample-wise PSNR across the first 12 logged test items. The 300-epoch model "
        "usually leads, while the 15-epoch model remains clearly undertrained."
    ),
    "video_frame_quality.png": (
        "Frame-wise PSNR and SSIM on the reference-backed sequence."
    ),
    "video_frame_visibility.png": (
        "Frame-wise visibility indicators for the sequential evaluation clip."
    ),
    "video_temporal_deltas.png": (
        "Temporal-delta comparison for the reference-backed sequence."
    ),
    "rtts_per_image_metrics.png": (
        "Per-image contrast and sharpness changes on the RTTS subset."
    ),
}


def set_cell_shading(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def add_caption(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(text)
    r.italic = True
    r.font.size = Pt(9.5)


def parse_refs(text: str) -> str:
    def repl(match: re.Match[str]) -> str:
        keys = [k.strip() for k in match.group(1).split(",")]
        nums = [str(CITE_NUM.get(k, "?")) for k in keys]
        return "[" + ", ".join(nums) + "]"

    return re.sub(r"\\cite\{([^}]+)\}", repl, text)


def strip_inline_tex(text: str) -> str:
    text = parse_refs(text)
    replacements = {
        "~": " ",
        r"\%": "%",
        r"\_": "_",
        r"\\": " ",
        r"\times": "×",
        r"\ell_1": "L1",
        r"\mathcal{L}": "L",
        r"\mu": "μ",
        r"\sigma": "σ",
        r"\beta": "β",
        r"\hat{J}": "Ĵ",
        r"\hat{J}(x)": "Ĵ(x)",
        r"\hat{J}": "Ĵ",
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)

    text = re.sub(r"\\textbf\{([^}]*)\}", r"\1", text)
    text = re.sub(r"\\emph\{([^}]*)\}", r"\1", text)
    text = re.sub(r"\\texttt\{([^}]*)\}", r"\1", text)
    text = re.sub(r"\\label\{[^}]+\}", "", text)
    text = re.sub(r"\\ref\{([^}]+)\}", lambda m: LABEL_TEXT.get(m.group(1), m.group(1)), text)
    text = re.sub(r"\\(bigl|bigr|left|right)", "", text)
    text = re.sub(r"\$([^$]+)\$", lambda m: m.group(1).replace("\\", ""), text)
    text = text.replace("{", "").replace("}", "")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def parse_section(path: Path) -> list[tuple[str, str]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    blocks: list[tuple[str, str]] = []
    buf: list[str] = []
    in_itemize = False
    in_equation = False
    eq_buf: list[str] = []
    in_figure = False
    in_table = False

    def flush_paragraph() -> None:
        if not buf:
            return
        text = strip_inline_tex(" ".join(buf))
        if text:
            blocks.append(("p", text))
        buf.clear()

    for raw in lines:
        line = raw.strip()
        if not line:
            flush_paragraph()
            continue
        if line.startswith("%"):
            continue
        if line.startswith(r"\begin{figure"):
            flush_paragraph()
            in_figure = True
            continue
        if line.startswith(r"\end{figure"):
            in_figure = False
            continue
        if in_figure:
            continue
        if line.startswith(r"\begin{table") or line.startswith(r"\begin{longtable"):
            flush_paragraph()
            in_table = True
            continue
        if line.startswith(r"\end{table") or line.startswith(r"\end{longtable"):
            in_table = False
            continue
        if in_table:
            continue
        if line.startswith(r"\input{"):
            flush_paragraph()
            continue
        if line.startswith(r"\section{"):
            flush_paragraph()
            blocks.append(("h1", strip_inline_tex(re.findall(r"\\section\{(.+)\}", line)[0])))
            continue
        if line.startswith(r"\subsection{"):
            flush_paragraph()
            blocks.append(("h2", strip_inline_tex(re.findall(r"\\subsection\{(.+)\}", line)[0])))
            continue
        if line.startswith(r"\begin{itemize}"):
            flush_paragraph()
            in_itemize = True
            continue
        if line.startswith(r"\end{itemize}"):
            in_itemize = False
            continue
        if in_itemize and line.startswith(r"\item"):
            flush_paragraph()
            blocks.append(("bullet", strip_inline_tex(line[5:].strip())))
            continue
        if line.startswith(r"\begin{equation}"):
            flush_paragraph()
            in_equation = True
            eq_buf = []
            continue
        if line.startswith(r"\end{equation}"):
            in_equation = False
            eq = strip_inline_tex(" ".join(eq_buf))
            if eq:
                blocks.append(("eq", eq))
            eq_buf = []
            continue
        if in_equation:
            eq_buf.append(line)
            continue
        buf.append(line)

    flush_paragraph()
    return blocks


def add_table(doc: Document, title: str, headers: list[str], rows: list[list[str]]) -> None:
    p = doc.add_paragraph()
    p.style = "Intense Quote"
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(title)
    run.bold = True

    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    hdr = table.rows[0].cells
    for i, head in enumerate(headers):
        hdr[i].text = head
        for para in hdr[i].paragraphs:
            para.runs[0].bold = True
            para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        set_cell_shading(hdr[i], "D9EAF7")

    for row in rows:
        cells = table.add_row().cells
        for i, val in enumerate(row):
            cells[i].text = val
            cells[i].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_paragraph()


def add_figure(doc: Document, filename: str, width: float = 5.8) -> None:
    path = FIGURES / filename
    if not path.exists():
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    run.add_picture(str(path), width=Inches(width))
    add_caption(doc, f"Figure. {FIGURE_CAPTIONS[filename]}")


def configure_doc(doc: Document) -> None:
    sec = doc.sections[0]
    sec.top_margin = Inches(0.8)
    sec.bottom_margin = Inches(0.75)
    sec.left_margin = Inches(0.8)
    sec.right_margin = Inches(0.8)

    styles = doc.styles
    styles["Normal"].font.name = "Times New Roman"
    styles["Normal"].font.size = Pt(11)
    for style_name in ("Title", "Heading 1", "Heading 2", "Intense Quote"):
        styles[style_name].font.name = "Times New Roman"
    styles["Title"].font.size = Pt(16)
    styles["Heading 1"].font.size = Pt(14)
    styles["Heading 2"].font.size = Pt(12)


def build_title(doc: Document) -> None:
    p = doc.add_paragraph()
    p.style = "Title"
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run(TITLE)

    for text in (AUTHORS, AFFILIATION):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(text)
        r.font.name = "Times New Roman"
        r.font.size = Pt(11)

    doc.add_paragraph()


def add_abstract(doc: Document, main_tex: str) -> None:
    doc.add_heading("Abstract", level=1)
    match = re.search(
        r"\\noindent\\textbf\{Abstract---\}(.*?)\\par\\vspace",
        main_tex,
        re.S,
    )
    if match:
        for para in match.group(1).strip().split("\n\n"):
            cleaned = strip_inline_tex(para)
            if cleaned:
                doc.add_paragraph(cleaned)

    m = re.search(r"\\noindent\\textbf\{Index Terms---\}\s*(.*)", main_tex)
    if m:
        p = doc.add_paragraph()
        r = p.add_run("Keywords: ")
        r.bold = True
        p.add_run(strip_inline_tex(m.group(1)))


def inject_assets(doc: Document, section_title: str, subsection_title: str | None) -> None:
    key = (section_title, subsection_title)
    if key == ("Proposed Method", "System Architecture"):
        add_figure(doc, "system_architecture.png", width=5.8)
    elif key == ("Experimental Setup", "Datasets"):
        add_figure(doc, "dataset_usage.png", width=5.1)
    elif key == ("Experimental Setup", "Training Configuration"):
        add_table(
            doc,
            "Table 1. Training configuration shared by all DehazeFormer-S experiments.",
            ["Item", "Configuration"],
            [
                ["Backbone", "DehazeFormer-S"],
                ["Codebase", "Official DehazeFormer repository commit 5af7c34"],
                ["Dataset", "RESIDE-IN (13,990 train / 500 test)"],
                ["Training schedules", "15, 50, and 300 epochs"],
                ["Optimizer", "AdamW"],
                ["Learning rate", "2 × 10^-4"],
                ["Loss", "L1 reconstruction loss"],
                ["Batch size", "16"],
                ["Patch size", "256"],
                ["Evaluation frequency", "Every epoch"],
                ["Hardware", "4 × H200, 32 CPU cores, 131072 MB memory"],
                ["Execution mode", "torchrun --nproc_per_node 4"],
            ],
        )
    elif key == ("Implementation Details", "Dataset Normalization"):
        add_table(
            doc,
            "Table 2. Dataset-normalization check before and after the filename-repair stage.",
            ["Preparation pass", "Train GT", "Train Hazy", "Test GT", "Test Hazy"],
            [
                ["Initial normalization", "1399", "13990", "50", "500"],
                ["Corrected normalization", "13990", "13990", "500", "500"],
            ],
        )
    elif key == ("Implementation Details", "Distributed Training"):
        add_table(
            doc,
            "Table 3. Summary of the three controlled DehazeFormer-S runs.",
            ["Run", "Epochs", "PSNR", "SSIM", "GPU", "CPU"],
            [
                ["15-epoch run", "15", "22.93", "0.893", "H200:4", "32"],
                ["50-epoch run", "50", "25.28", "0.911", "H200:4", "32"],
                ["300-epoch run", "300", "27.56", "0.945", "H200:4", "32"],
            ],
        )
    elif key == ("Results", "Paired Benchmark Performance"):
        add_table(
            doc,
            "Table 4. Main RESIDE-Indoor results for the controlled training-duration study.",
            ["Training Schedule", "Epochs", "Mean PSNR (dB)", "Mean SSIM"],
            [
                ["15 epochs", "15", "22.93", "0.893"],
                ["50 epochs", "50", "25.28", "0.911"],
                ["300 epochs", "300", "27.56", "0.945"],
            ],
        )
        add_figure(doc, "training_comparison.png", width=5.0)
    elif key == ("Results", "Qualitative Reconstruction on RESIDE"):
        add_figure(doc, "reside_qualitative_grid.png", width=5.9)
    elif key == ("Results", "Real-Image Validation on RTTS"):
        add_figure(doc, "rtts_before_after_grid.png", width=5.9)
        add_table(
            doc,
            "Table 5. Summary statistics on the processed RTTS subset using the final 300-epoch model.",
            ["Statistic", "Input", "Output"],
            [
                ["Images processed", "6", "6"],
                ["Mean contrast", "34.47", "52.95"],
                ["Mean sharpness", "1011.83", "1333.53"],
                ["Mean width", "649.00", "649.00"],
                ["Mean height", "467.83", "467.83"],
            ],
        )
        add_figure(doc, "rtts_quality_chart.png", width=5.0)
    elif key == ("Results", "Sequential Offline Evaluation"):
        add_figure(doc, "video_verification_grid.png", width=5.9)
    elif key == ("Extended Experimental Analysis", "Logged Sample-Wise Benchmark Behavior"):
        add_table(
            doc,
            "Table 6. Per-sample PSNR/SSIM for the first 12 test items visible in the logged evaluation stream.",
            [
                "Index",
                "15e PSNR",
                "15e SSIM",
                "50e PSNR",
                "50e SSIM",
                "300e PSNR",
                "300e SSIM",
            ],
            [
                ["0", "25.02", "0.925", "28.26", "0.960", "28.77", "0.962"],
                ["1", "16.41", "0.815", "22.74", "0.878", "23.67", "0.907"],
                ["2", "23.77", "0.915", "27.74", "0.954", "28.00", "0.958"],
                ["3", "22.59", "0.905", "27.19", "0.948", "27.34", "0.953"],
                ["4", "21.45", "0.894", "26.60", "0.941", "26.77", "0.948"],
                ["5", "20.40", "0.881", "25.98", "0.933", "26.21", "0.943"],
                ["6", "19.46", "0.868", "25.33", "0.922", "25.68", "0.937"],
                ["7", "18.59", "0.854", "24.69", "0.911", "25.19", "0.931"],
                ["8", "17.79", "0.841", "24.03", "0.899", "24.71", "0.923"],
                ["9", "17.07", "0.828", "23.38", "0.887", "24.22", "0.915"],
                ["10", "27.87", "0.913", "27.86", "0.945", "31.21", "0.962"],
                ["11", "17.65", "0.815", "24.34", "0.878", "25.92", "0.918"],
            ],
        )
        add_figure(doc, "samplewise_psnr_progression.png", width=5.1)
    elif key == ("Extended Experimental Analysis", "Frame-Wise Sequential Analysis"):
        add_figure(doc, "video_frame_quality.png", width=5.7)
        add_figure(doc, "video_frame_visibility.png", width=5.7)
        add_figure(doc, "video_temporal_deltas.png", width=5.3)
    elif key == ("Extended Experimental Analysis", "Image-Wise Behavior on RTTS"):
        add_figure(doc, "rtts_per_image_metrics.png", width=5.7)


def build_body(doc: Document) -> None:
    current_section = None
    current_subsection = None

    for filename in SECTION_FILES:
        blocks = parse_section(SECTIONS / filename)
        for kind, text in blocks:
            if kind == "h1":
                current_section = text
                current_subsection = None
                doc.add_heading(text, level=1)
            elif kind == "h2":
                current_subsection = text
                doc.add_heading(text, level=2)
                inject_assets(doc, current_section or "", current_subsection)
            elif kind == "p":
                doc.add_paragraph(text)
            elif kind == "bullet":
                doc.add_paragraph(text, style="List Bullet")
            elif kind == "eq":
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                r = p.add_run(text)
                r.italic = True
            else:
                continue


def add_references(doc: Document) -> None:
    doc.add_heading("References", level=1)
    for ref in REFERENCES:
        doc.add_paragraph(ref)


def main() -> None:
    doc = Document()
    configure_doc(doc)
    build_title(doc)
    main_tex = (ROOT / "ieee_main.tex").read_text(encoding="utf-8")
    add_abstract(doc, main_tex)
    build_body(doc)
    add_references(doc)
    doc.save(OUTPUT)
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    main()
