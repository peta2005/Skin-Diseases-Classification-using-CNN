import os

def download_ham10000():
    print('=== HAM10000 DATASET DOWNLOAD ===')
    print('1. Go to: https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000')
    print('2. Create free Kaggle account if needed')
    print('3. Click "Download" button')
    print('4. Save these files to data/raw/ folder:')
    print('   - HAM10000_images_part_1.zip')
    print('   - HAM10000_images_part_2.zip')
    print('   - HAM10000_metadata.csv')
    print('')
    print('Note: Total size ~5GB')
    
    # Create data folders
    os.makedirs('../data/raw', exist_ok=True)
    os.makedirs('../data/processed', exist_ok=True)
    print('✅ Created data folders')

if __name__ == '__main__':
    download_ham10000()