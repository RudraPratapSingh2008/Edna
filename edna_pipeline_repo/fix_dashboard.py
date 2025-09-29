#!/usr/bin/env python3
"""
Quick fix script to clean up the broken dashboard.py file
"""

# Read the dashboard file
with open('dashboard.py', 'r', encoding='utf-8') as f:
    content = f.read()

# Find the problematic section and replace it
lines = content.split('\n')
cleaned_lines = []
skip_mode = False

for i, line in enumerate(lines):
    # Start skipping after the run_enhanced_marine_analysis function
    if 'def run_enhanced_marine_analysis' in line:
        cleaned_lines.append(line)
        cleaned_lines.append('    """Simplified analysis function - now using inline analysis in upload page"""')
        cleaned_lines.append('    st.info("⚠️ This function is deprecated. Analysis now runs inline on the upload page.")')
        cleaned_lines.append('    return')
        cleaned_lines.append('')
        skip_mode = True
        continue
    
    # Stop skipping when we reach parse_fastq_simple or other function definitions
    if skip_mode and (line.startswith('def ') or line.startswith('if __name__')):
        skip_mode = False
    
    # Add lines that are not in skip mode and not problematic
    if not skip_mode:
        cleaned_lines.append(line)

# Write the cleaned content
with open('dashboard_fixed.py', 'w', encoding='utf-8') as f:
    f.write('\n'.join(cleaned_lines))

print("Dashboard fixed and saved as dashboard_fixed.py")