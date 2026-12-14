---
name: PDF Forms
description: Fill and flatten PDF forms. Use when the user asks to fill out, complete, or submit a PDF form.
version: 1.0.0
triggers: [pdf, form, fill out, flatten]
allowed_tools: [fs.read, fs.write]
---
# PDF Forms

1. Identify all fillable fields in the source PDF.
2. Fill them from the data the user provided (ask for anything missing).
3. Flatten the result so fields are no longer editable, then hand back the final file.

This is an example skill, included to show the expected SKILL.md shape.
Delete this directory once you've installed real skills.
