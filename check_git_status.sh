#!/bin/bash
# Helper script to check what files would be committed to git

echo "=========================================="
echo "Git Status Check for LoRA Fine-Tuning"
echo "=========================================="
echo ""

# Check if git is initialized
if [ ! -d .git ]; then
    echo "⚠️  Git repository not initialized yet."
    echo "   Run: git init"
    echo ""
fi

# Show .gitignore status
echo "📋 .gitignore file:"
if [ -f .gitignore ]; then
    echo "   ✅ Found .gitignore"
    echo "   Lines: $(wc -l < .gitignore)"
else
    echo "   ❌ .gitignore not found!"
fi
echo ""

# Check for large files that should be ignored
echo "🔍 Checking for large files that should be ignored:"
echo ""

# Check for model files
SAFETENSORS=$(find . -name "*.safetensors" -type f 2>/dev/null | wc -l)
if [ "$SAFETENSORS" -gt 0 ]; then
    echo "   ⚠️  Found $SAFETENSORS .safetensors files (should be ignored)"
    find . -name "*.safetensors" -type f 2>/dev/null | head -3 | while read f; do
        size=$(du -h "$f" 2>/dev/null | cut -f1)
        echo "      - $f ($size)"
    done
else
    echo "   ✅ No .safetensors files found (good)"
fi

# Check for outputs directory
if [ -d "outputs" ]; then
    echo "   ⚠️  Found outputs/ directory (should be ignored)"
else
    echo "   ✅ No outputs/ directory found (good)"
fi

# Check for wandb directory
if [ -d "wandb" ] || [ -d "src/medgemma_tuning/wandb" ] || [ -d "src/siglip/wandb" ]; then
    echo "   ⚠️  Found wandb/ directories (should be ignored)"
else
    echo "   ✅ No wandb/ directories found (good)"
fi

# Check for dataset files
ARROW_FILES=$(find . -name "*.arrow" -type f 2>/dev/null | wc -l)
if [ "$ARROW_FILES" -gt 0 ]; then
    echo "   ⚠️  Found $ARROW_FILES .arrow files (should be ignored)"
else
    echo "   ✅ No .arrow files found (good)"
fi

echo ""

# Show what would be tracked (if git is initialized)
if [ -d .git ]; then
    echo "📊 Files that would be tracked (if .gitignore is working):"
    echo ""
    
    # Use git to check what would be added
    git status --short 2>/dev/null | head -20
    if [ $? -eq 0 ]; then
        echo ""
        echo "   (Showing first 20 files. Run 'git status' for full list)"
    else
        echo "   Run 'git add .' and 'git status' to see what would be committed"
    fi
    
    echo ""
    echo "💾 File size summary of tracked files:"
    git ls-files 2>/dev/null | xargs du -ch 2>/dev/null | tail -1
else
    echo "📊 To see what would be tracked:"
    echo "   1. Run: git init"
    echo "   2. Run: git add ."
    echo "   3. Run: git status"
fi

echo ""
echo "=========================================="
echo "✅ Check complete!"
echo ""
echo "Next steps:"
echo "  1. Review GIT_COMMIT_GUIDE.md for detailed instructions"
echo "  2. Initialize git: git init"
echo "  3. Add files: git add ."
echo "  4. Verify: git status"
echo "  5. Commit: git commit -m 'Initial commit'"
echo "=========================================="

