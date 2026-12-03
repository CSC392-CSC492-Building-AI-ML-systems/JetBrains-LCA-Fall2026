import argparse
import os
import sys
from pysilfont import FTML, Font, readGlyphData, makeFileName, write_to_file, _lineTo, _copyFontInfo, _csvWarning, add_lookup_to_feature_

def main():
    parser = argparse.ArgumentParser(description="Generate FTML from UFO and Glyph Data CSV")
    parser.add_argument("--input-ufo", required=True, help="Input UFO file path")
    parser.add_argument("--output-file", required=True, help="Output FTML file path")
    parser.add_argument("--glyph-csv", required=True, help="Glyph data CSV file path")
    parser.add_argument("--font-code", help="Font code identifier")
    parser.add_argument("--log-file", help="Log file name")
    parser.add_argument("--lang-tags", nargs="+", help="List of BCP47 language tags")
    parser.add_argument("--enable-rtl", action="store_true", help="Enable right-to-left features")
    parser.add_argument("--disable-render-check", action="store_true", help="Disable rendering check")
    parser.add_argument("--test-name", help="Test name")
    parser.add_argument("--font-source", help="Font source identifier")
    parser.add_argument("--text-scaling", type=float, help="Text scaling factor")
    parser.add_argument("--anchor-regex", help="Anchor points regular expression")
    parser.add_argument("--total-width", type=float, help="Total width of all string column")
    parser.add_argument("--xsl-stylesheet", help="Path to XSL stylesheet")
    
    args = parser.parse_args()

    # Initialize FTML document
    ftml_doc = FTML()
    
    # Load font from UFO
    try:
        font_obj = Font(args.input_ufo)
    except Exception as e:
        print(f"Error loading UFO: {e}")
        sys.exit(1)

    # Read glyph data from CSV
    try:
        glyph_data = readGlyphData(args.glyph_csv)
    except Exception as e:
        print(f"Error reading glyph CSV: {e}")
        sys.exit(1)

    # Copy font info
    font_info = _copyFontInfo(font_obj)
    if args.font_code:
        font_info['font_code'] = args.font_code
    if args.font_source:
        font_info['font_source'] = args.font_source

    # Configure FTML document
    ftml_doc.set_font_info(font_info)
    if args.lang_tags:
        ftml_doc.set_lang_tags(args.lang_tags)
    if args.enable_rtl:
        ftml_doc.enable_rtl_features()
    if args.disable_render_check:
        ftml_doc.disable_render_check()
    if args.test_name:
        ftml_doc.set_test_name(args.test_name)
    if args.text_scaling:
        ftml_doc.set_text_scaling(args.text_scaling)
    if args.anchor_regex:
        ftml_doc.set_anchor_regex(args.anchor_regex)
    if args.total_width:
        ftml_doc.set_total_width(args.total_width)

    # Add encoded characters
    ftml_doc.add_encoded_chars(glyph_data)

    # Add unencoded specials and ligatures
    ftml_doc.add_unencoded_specials(glyph_data)
    ftml_doc.add_ligatures(glyph_data)

    # Add Lam-Alef data
    ftml_doc.add_lam_alef_data(glyph_data)

    # Add diacritic attachment data
    ftml_doc.add_diacritic_attachment_data(glyph_data)

    # Apply XSL stylesheet if provided
    if args.xsl_stylesheet and os.path.exists(args.xsl_stylesheet):
        ftml_doc.apply_xsl(args.xsl_stylesheet)

    # Generate output filename if not specified
    output_path = args.output_file
    if not output_path:
        output_path = makeFileName(ftml_doc)

    # Write to file
    try:
        write_to_file(ftml_doc, output_path)
        print(f"FTML document successfully written to {output_path}")
    except Exception as e:
        print(f"Error writing FTML file: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()