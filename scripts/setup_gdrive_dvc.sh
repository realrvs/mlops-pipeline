#!/bin/bash

# Script для настройки DVC с Google Drive

echo "Setting up DVC with Google Drive..."

# Проверка установки DVC
if ! command -v dvc &> /dev/null; then
    echo "DVC not found. Installing..."
    pip install dvc dvc-gdrive
fi

# Инициализация DVC если не инициализирован
if [ ! -d ".dvc" ]; then
    echo "Initializing DVC..."
    dvc init
fi

# Настройка remote storage
echo "Configuring Google Drive remote..."

# Вариант 1: Использование OAuth (интерактивный)
# dvc remote add -d storage gdrive://<folder-id>
# dvc remote modify storage gdrive_user_credentials_file user_credentials.json

# Вариант 2: Использование Service Account (рекомендуется для CI/CD)
# Создайте service account в Google Cloud Console
# Скачайте JSON ключ и сохраните как gdrive-service-account.json

if [ -f "gdrive-service-account.json" ]; then
    echo "Using service account authentication..."
    dvc remote add -d storage gdrive://<YOUR_FOLDER_ID>
    dvc remote modify storage gdrive_use_service_account true
    dvc remote modify storage gdrive_service_account_json_file_path gdrive-service-account.json
else
    echo "Service account file not found. Please set up authentication manually:"
    echo "1. Create a folder in Google Drive and get its ID"
    echo "2. Run: dvc remote add -d storage gdrive://<folder-id>"
    echo "3. Run: dvc remote modify storage gdrive_user_credentials_file user_credentials.json"
fi

echo "DVC Google Drive setup complete!"

# Проверка конфигурации
dvc remote list

echo "To pull data, run: dvc pull"
echo "To push data, run: dvc push"