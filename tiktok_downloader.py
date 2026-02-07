import os
import json
from flask import Flask, render_template, request, jsonify, send_file
import yt_dlp
import tempfile
import uuid

app = Flask(__name__)

def download_tiktok_video(url):
    """Download TikTok video using yt-dlp"""
    try:
        # Create a temporary directory for downloads
        temp_dir = tempfile.gettempdir()
        filename = f"tiktok_{uuid.uuid4().hex}"
        
        ydl_opts = {
            'outtmpl': os.path.join(temp_dir, f'{filename}.%(ext)s'),
            'format': 'best',
            'noplaylist': True,
            'updatetime': False,
        }
        
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=True)
            
            # Find the downloaded file
            downloaded_files = []
            for file in os.listdir(temp_dir):
                if file.startswith(filename):
                    downloaded_files.append(os.path.join(temp_dir, file))
            
            if downloaded_files:
                return downloaded_files[0], info
            else:
                return None, info
                
    except Exception as e:
        print(f"Error downloading TikTok video: {str(e)}")
        return None, None

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/download', methods=['POST'])
def download():
    data = request.json
    url = data.get('url')
    
    if not url:
        return jsonify({'error': 'No URL provided'}), 400
    
    # Validate URL format
    if 'tiktok.com' not in url.lower():
        return jsonify({'error': 'Invalid TikTok URL'}), 400
    
    try:
        video_path, info = download_tiktok_video(url)
        
        if video_path and os.path.exists(video_path):
            # Return the file path for download
            return jsonify({
                'success': True,
                'filename': os.path.basename(video_path),
                'filesize': os.path.getsize(video_path),
                'title': info.get('title', 'TikTok Video') if info else 'TikTok Video'
            })
        else:
            return jsonify({'error': 'Failed to download video'}), 500
            
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/get_video/<filename>')
def get_video(filename):
    temp_dir = tempfile.gettempdir()
    filepath = os.path.join(temp_dir, filename)
    
    if os.path.exists(filepath):
        return send_file(filepath, as_attachment=True)
    else:
        return jsonify({'error': 'File not found'}), 404

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)