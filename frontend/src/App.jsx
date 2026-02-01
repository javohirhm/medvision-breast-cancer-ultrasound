import { useState, useCallback } from 'react'
import { useDropzone } from 'react-dropzone'
import { motion, AnimatePresence } from 'framer-motion'
import { FiUploadCloud, FiActivity, FiAlertCircle, FiCheckCircle, FiInfo, FiX, FiZap, FiShield, FiClock } from 'react-icons/fi'
import { BarChart, Bar, XAxis, YAxis, ResponsiveContainer, Cell } from 'recharts'
import axios from 'axios'
import './App.css'

const API_URL = 'http://localhost:8000'

function App() {
  const [image, setImage] = useState(null)
  const [imagePreview, setImagePreview] = useState(null)
  const [results, setResults] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)
  const [showOverlay, setShowOverlay] = useState(true)
  const [history, setHistory] = useState([])

  const onDrop = useCallback((acceptedFiles) => {
    const file = acceptedFiles[0]
    if (file) {
      setImage(file)
      setImagePreview(URL.createObjectURL(file))
      setResults(null)
      setError(null)
    }
  }, [])

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop,
    accept: { 'image/*': ['.png', '.jpg', '.jpeg', '.bmp'] },
    multiple: false
  })

  const analyzeImage = async () => {
    if (!image) return

    setLoading(true)
    setError(null)

    const formData = new FormData()
    formData.append('file', image)

    try {
      const response = await axios.post(`${API_URL}/predict`, formData, {
        headers: { 'Content-Type': 'multipart/form-data' }
      })
      setResults(response.data)
      setHistory(prev => [{
        id: Date.now(),
        filename: image.name,
        result: response.data,
        timestamp: new Date().toLocaleTimeString()
      }, ...prev].slice(0, 5))
    } catch (err) {
      setError(err.response?.data?.detail || 'Failed to analyze image. Please try again.')
    } finally {
      setLoading(false)
    }
  }

  const resetAnalysis = () => {
    setImage(null)
    setImagePreview(null)
    setResults(null)
    setError(null)
  }

  const chartData = results ? [
    { name: 'Normal', value: results.classification.probabilities.Normal * 100, color: '#10B981' },
    { name: 'Benign', value: results.classification.probabilities.Benign * 100, color: '#F59E0B' },
    { name: 'Malignant', value: results.classification.probabilities.Malignant * 100, color: '#EF4444' }
  ] : []

  return (
    <div className="app">
      {/* Header */}
      <header className="header">
        <div className="header-content">
          <div className="logo">
            <FiActivity className="logo-icon" />
            <div>
              <h1>MedVision AI</h1>
              <span className="tagline">Breast Ultrasound Analysis</span>
            </div>
          </div>
          <div className="header-badge">
            <FiShield /> Research Demo
          </div>
        </div>
      </header>

      <main className="main">
        {/* Left Panel - Upload */}
        <section className="panel upload-panel">
          <h2><FiUploadCloud /> Upload Image</h2>

          <div
            {...getRootProps()}
            className={`dropzone ${isDragActive ? 'active' : ''} ${imagePreview ? 'has-image' : ''}`}
          >
            <input {...getInputProps()} />
            {imagePreview ? (
              <div className="preview-container">
                <img src={imagePreview} alt="Preview" className="preview-image" />
                <button className="remove-btn" onClick={(e) => { e.stopPropagation(); resetAnalysis(); }}>
                  <FiX />
                </button>
              </div>
            ) : (
              <div className="dropzone-content">
                <FiUploadCloud className="dropzone-icon" />
                <p className="dropzone-text">
                  {isDragActive ? 'Drop the image here' : 'Drag & drop ultrasound image'}
                </p>
                <span className="dropzone-hint">or click to browse</span>
                <span className="dropzone-formats">PNG, JPG, JPEG, BMP</span>
              </div>
            )}
          </div>

          {imagePreview && (
            <motion.button
              initial={{ opacity: 0, y: 10 }}
              animate={{ opacity: 1, y: 0 }}
              className="analyze-btn"
              onClick={analyzeImage}
              disabled={loading}
            >
              {loading ? (
                <>
                  <span className="spinner"></span>
                  Analyzing...
                </>
              ) : (
                <>
                  <FiZap /> Analyze Image
                </>
              )}
            </motion.button>
          )}

          {error && (
            <motion.div
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              className="error-message"
            >
              <FiAlertCircle /> {error}
            </motion.div>
          )}

          {/* History */}
          {history.length > 0 && (
            <div className="history-section">
              <h3><FiClock /> Recent Analyses</h3>
              <div className="history-list">
                {history.map((item) => (
                  <div key={item.id} className="history-item" onClick={() => setResults(item.result)}>
                    <span className="history-dot" style={{ background: item.result.classification.color }}></span>
                    <span className="history-name">{item.filename?.slice(0, 20) || 'Image'}</span>
                    <span className="history-label">{item.result.classification.label}</span>
                    <span className="history-time">{item.timestamp}</span>
                  </div>
                ))}
              </div>
            </div>
          )}
        </section>

        {/* Right Panel - Results */}
        <section className="panel results-panel">
          <AnimatePresence mode="wait">
            {results ? (
              <motion.div
                key="results"
                initial={{ opacity: 0, y: 20 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -20 }}
                className="results-content"
              >
                {/* Classification Result */}
                <div className="result-card classification-card">
                  <div className="card-header">
                    <h3>Classification Result</h3>
                    <span className="processing-time">
                      <FiZap /> {results.metadata.processing_time_ms}ms
                    </span>
                  </div>

                  <div className="classification-result">
                    <div
                      className="result-badge"
                      style={{
                        background: `${results.classification.color}20`,
                        borderColor: results.classification.color,
                        color: results.classification.color
                      }}
                    >
                      {results.classification.label}
                    </div>
                    <div className="confidence-display">
                      <span className="confidence-value">{results.classification.confidence_percent}%</span>
                      <span className="confidence-label">Confidence</span>
                    </div>
                  </div>

                  {/* Confidence Warning */}
                  {results.classification.confidence < 0.7 && (
                    <div className="warning-banner">
                      <FiAlertCircle /> Low confidence - consider additional imaging
                    </div>
                  )}

                  {/* Probability Chart */}
                  <div className="chart-container">
                    <h4>Class Probabilities</h4>
                    <ResponsiveContainer width="100%" height={120}>
                      <BarChart data={chartData} layout="vertical">
                        <XAxis type="number" domain={[0, 100]} hide />
                        <YAxis type="category" dataKey="name" width={80} tick={{ fill: '#64748b', fontSize: 12 }} />
                        <Bar dataKey="value" radius={[0, 4, 4, 0]}>
                          {chartData.map((entry, index) => (
                            <Cell key={index} fill={entry.color} />
                          ))}
                        </Bar>
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </div>

                {/* Segmentation Result */}
                <div className="result-card segmentation-card">
                  <div className="card-header">
                    <h3>Tumor Segmentation</h3>
                    <label className="toggle-label">
                      <input
                        type="checkbox"
                        checked={showOverlay}
                        onChange={(e) => setShowOverlay(e.target.checked)}
                      />
                      <span className="toggle-slider"></span>
                      Show Overlay
                    </label>
                  </div>

                  <div className="segmentation-display">
                    <div className="image-comparison">
                      <div className="comparison-image">
                        <span className="image-label">Original</span>
                        <img
                          src={`data:image/png;base64,${results.segmentation.original_base64}`}
                          alt="Original"
                        />
                      </div>
                      <div className="comparison-image">
                        <span className="image-label">{showOverlay ? 'Overlay' : 'Mask'}</span>
                        <img
                          src={`data:image/png;base64,${showOverlay ? results.segmentation.overlay_base64 : results.segmentation.mask_base64}`}
                          alt="Segmentation"
                        />
                      </div>
                    </div>

                    <div className="tumor-metrics">
                      <div className="metric">
                        <span className="metric-value">{results.segmentation.tumor_area_pixels.toLocaleString()}</span>
                        <span className="metric-label">Tumor Pixels</span>
                      </div>
                      <div className="metric">
                        <span className="metric-value">{results.segmentation.tumor_percentage}%</span>
                        <span className="metric-label">Coverage</span>
                      </div>
                    </div>
                  </div>
                </div>

                {/* Risk Assessment */}
                <div className="result-card risk-card">
                  <div className="card-header">
                    <h3>Clinical Assessment</h3>
                  </div>

                  <div className="risk-display">
                    <div
                      className="risk-badge"
                      style={{
                        background: `${results.risk_assessment.risk_color}15`,
                        borderColor: results.risk_assessment.risk_color,
                        color: results.risk_assessment.risk_color
                      }}
                    >
                      <FiShield />
                      {results.risk_assessment.risk_level} Risk
                    </div>

                    <div className="recommendations">
                      <h4>Recommendations</h4>
                      <ul>
                        {results.risk_assessment.recommendations.map((rec, i) => (
                          <li key={i}>
                            <FiCheckCircle className="rec-icon" />
                            {rec}
                          </li>
                        ))}
                      </ul>
                    </div>
                  </div>
                </div>

                {/* Disclaimer */}
                <div className="disclaimer">
                  <FiInfo />
                  <p>{results.disclaimer}</p>
                </div>
              </motion.div>
            ) : (
              <motion.div
                key="empty"
                initial={{ opacity: 0 }}
                animate={{ opacity: 1 }}
                exit={{ opacity: 0 }}
                className="empty-state"
              >
                <FiActivity className="empty-icon" />
                <h3>Ready for Analysis</h3>
                <p>Upload a breast ultrasound image to get AI-powered classification and tumor segmentation results.</p>

                <div className="features-grid">
                  <div className="feature">
                    <div className="feature-icon" style={{ background: '#10B98120', color: '#10B981' }}>
                      <FiCheckCircle />
                    </div>
                    <h4>Classification</h4>
                    <p>Normal, Benign, or Malignant</p>
                  </div>
                  <div className="feature">
                    <div className="feature-icon" style={{ background: '#3B82F620', color: '#3B82F6' }}>
                      <FiActivity />
                    </div>
                    <h4>Segmentation</h4>
                    <p>Precise tumor localization</p>
                  </div>
                  <div className="feature">
                    <div className="feature-icon" style={{ background: '#8B5CF620', color: '#8B5CF6' }}>
                      <FiShield />
                    </div>
                    <h4>Risk Assessment</h4>
                    <p>Clinical recommendations</p>
                  </div>
                </div>
              </motion.div>
            )}
          </AnimatePresence>
        </section>
      </main>

      {/* Footer */}
      <footer className="footer">
        <p>MedVision AI &copy; 2025 | For Research & Demonstration Only</p>
      </footer>
    </div>
  )
}

export default App
