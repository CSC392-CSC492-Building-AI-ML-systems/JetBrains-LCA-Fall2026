import argparse
import sys
import os
from pysilfont import FTML, Font, readGlyphData, makeFileName, write_to_file, _csvWarning

def main():
    parser = argparse.ArgumentParser(description='Generate FTML from UFO and Glyph Data CSV')
    parser.add_argument('--input-ufo', required=True, help='Input UFO file path')
    parser.add_argument('--output-file', required=True, help='Output FTML file path')
    parser.add_argument('--glyph-csv', required=True, help='Glyph data CSV file path')
    parser.add_argument('--font-code', help='Font code identifier')
    parser.add_argument('--log-file', help='Log file name')
    parser.add_argument('--lang-tags', nargs='+', help='List of BCP47 language tags')
    parser.add_argument('--enable-rtl', action='store_true', help='Enable right-to-left features')
    parser.add_argument('--disable-render-check', action='store_true', help='Disable rendering check')
    parser.add_argument('--test-name', help='Custom test name')
    parser.add_argument('--font-source', help='Font source identifier')
    parser.add_argument('--text-scale', type=float, help='Text scaling factor')
    parser.add_argument('--anchor-regex', help='Anchor points regular expression')
    parser.add_argument('--total-width', type=float, help='Total width of all string column')
    parser.add_argument('--xsl-stylesheet', help='Path to XSL stylesheet')
    
    args = parser.parse_args()

    # Initialize FTML document
    ftml_doc = FTML()
    
    # Load font
    try:
        font_obj = Font(args.input_ufo)
    except Exception as e:
        print(f"Error loading UFO: {e}")
        sys.exit(1)

    # Read glyph data
    glyph_data = readGlyphData(args.glyph_csv)
    
    # Initialize font info
    font_info = font_obj.fontInfo()
    
    # Set optional parameters
    if args.font_code:
        font_info.set('fontCode', args.font_code)
    if args.test_name:
        ftml_doc.setTestName(args.test_name)
    if args.font_source:
        ftml_doc.setFontSource(args.font_source)
    if args.text_scale:
        ftml_doc.setTextScale(args.text_scale)
    if args.enable_rtl:
        ftml_doc.setEnableRTL(True)
    if args.disable_render_check:
        ftml_doc.setDisableRenderCheck(True)
    if args.lang_tags:
        ftml_doc.setLangTags(args.lang_tags)
    if args.total_width:
        ftml_doc.setTotalWidth(args.total_width)
    if args.anchor_regex:
        ftml_doc.setAnchorRegex(args.anchor_regex)
    
    # Add encoded characters
    ftml_doc.addEncodedCharacters(glyph_data)
    
    # Add unencoded specials and ligatures
    ftml_doc.addUnencodedSpecialsAndLigatures(glyph_data)
    
    # Add Lam-Alef data
    ftml_doc.addLamAlefData(glyph_data)
    
    # Add diacritic attachment data
    ftml_doc.addDiacriticAttachmentData(glyph_data)
    
    # Write output
    output_path = args.output_file
    if args.xsl_stylesheet:
        write_to_file(ftml_doc, output_path, stylesheet=args.xsl_stylesheet)
    else:
        write_to_file(ftml_doc, output_path)
    
    if args.log_file:
        with open(args.log_file, 'w') as log:
            log.write(f"FTML generation completed for {output_path}\n")

if __name__ == '__main__':
    main()