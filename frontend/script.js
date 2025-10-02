document.addEventListener('DOMContentLoaded', function() {
    const uploadArea = document.getElementById('uploadArea');
    const uploadContent = document.getElementById('uploadContent');
    const previewContainer = document.getElementById('previewContainer');
    const fileInput = document.getElementById('fileInput');
    const predictBtn = document.getElementById('predictBtn');
    const resultSection = document.getElementById('resultSection');
    const loading = document.getElementById('loading');
    const previewImage = document.getElementById('previewImage');
    const resultImage = document.getElementById('resultImage');
    const resultText = document.getElementById('resultText');
    const confidenceText = document.getElementById('confidenceText');
    const resultBox = document.getElementById('resultBox');
    const resetBtn = document.getElementById('resetBtn');

    let selectedFile = null;

    // Upload area click event
    uploadArea.addEventListener('click', (e) => {
        // Don't trigger file input if clicking on preview container
        if (!e.target.closest('.preview-container')) {
            fileInput.click();
        }
    });

    // File input change event
    fileInput.addEventListener('change', handleFileSelect);

    // Drag and drop events
    uploadArea.addEventListener('dragover', (e) => {
        e.preventDefault();
        uploadArea.classList.add('dragover');
    });

    uploadArea.addEventListener('dragleave', () => {
        uploadArea.classList.remove('dragover');
    });

    uploadArea.addEventListener('drop', (e) => {
        e.preventDefault();
        uploadArea.classList.remove('dragover');
        
        if (e.dataTransfer.files.length) {
            handleFile(e.dataTransfer.files[0]);
        }
    });

    // Predict button click event
    predictBtn.addEventListener('click', predictPneumonia);

    // Reset button click event
    resetBtn.addEventListener('click', resetForm);

    function handleFileSelect(e) {
        if (e.target.files.length) {
            handleFile(e.target.files[0]);
        }
    }

    function handleFile(file) {
        // Check if file is an image
        if (!file.type.match('image.*')) {
            alert('Please upload an image file (JPEG, PNG, etc.)');
            return;
        }

        // Check file size (max 10MB)
        if (file.size > 10 * 1024 * 1024) {
            alert('Please upload an image smaller than 10MB');
            return;
        }

        selectedFile = file;
        
        // Preview image
        const reader = new FileReader();
        reader.onload = function(e) {
            previewImage.src = e.target.result;
            
            // Show preview container and hide upload content
            uploadContent.style.display = 'none';
            previewContainer.style.display = 'block';
            
            // Enable predict button
            predictBtn.disabled = false;
        };
        reader.readAsDataURL(file);
    }

    function changeImage() {
        // Reset to upload state
        uploadContent.style.display = 'block';
        previewContainer.style.display = 'none';
        fileInput.value = '';
        selectedFile = null;
        predictBtn.disabled = true;
    }

    function predictPneumonia() {
        if (!selectedFile) return;

        // Show loading, hide other sections
        loading.style.display = 'block';
        resultSection.style.display = 'none';
        predictBtn.disabled = true;

        // Create form data
        const formData = new FormData();
        formData.append('file', selectedFile);

        // Send prediction request to Flask backend
        fetch('http://localhost:5000/predict', {
            method: 'POST',
            body: formData
        })
        .then(response => {
            if (!response.ok) {
                throw new Error('Network response was not ok');
            }
            return response.json();
        })
        .then(data => {
            // Hide loading
            loading.style.display = 'none';
            
            if (data.error) {
                alert('Error: ' + data.error);
                predictBtn.disabled = false;
                return;
            }

            // Display result
            resultText.textContent = data.result;
            confidenceText.textContent = `Confidence: ${data.confidence}%`;
            
            // Style based on result
            resultBox.className = 'result-box';
            if (data.result === 'NORMAL') {
                resultBox.classList.add('normal');
                resultText.style.color = '#10b981';
            } else {
                resultBox.classList.add('pneumonia');
                resultText.style.color = '#ef4444';
            }
            
            // Update result image with the processed image from server
            if (data.image_url) {
                resultImage.src = data.image_url;
            }
            
            // Show result section
            resultSection.style.display = 'block';
            
            // Scroll to results
            resultSection.scrollIntoView({ behavior: 'smooth' });
        })
        .catch(error => {
            console.error('Error:', error);
            loading.style.display = 'none';
            predictBtn.disabled = false;
            alert('Error connecting to Flask backend. Make sure Flask is running on port 5000. Error: ' + error.message);
        });
    }

    function resetForm() {
        // Reset everything
        fileInput.value = '';
        selectedFile = null;
        uploadContent.style.display = 'block';
        previewContainer.style.display = 'none';
        resultSection.style.display = 'none';
        previewImage.src = '';
        resultImage.src = '';
        predictBtn.disabled = true;
        
        // Reset result styling
        resultBox.className = 'result-box';
        resultText.style.color = '';
        resultText.textContent = 'Result will appear here';
        confidenceText.textContent = 'Confidence: --%';
        
        // Scroll back to top
        window.scrollTo({ top: 0, behavior: 'smooth' });
    }

    // Add some interactive effects
    predictBtn.addEventListener('mouseenter', function() {
        if (!this.disabled) {
            this.style.transform = 'translateY(-2px)';
        }
    });

    predictBtn.addEventListener('mouseleave', function() {
        this.style.transform = 'translateY(0)';
    });

    // Make changeImage function globally available
    window.changeImage = changeImage;
});