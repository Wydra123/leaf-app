import { useRef, useState, type DragEvent, type KeyboardEvent } from 'react';
import { ACCEPT_ATTR, validateFile } from '../api';

interface Props {
  file: File | null;
  previewUrl: string | null;
  disabled?: boolean;
  onFile: (file: File) => void;
  onInvalid: (message: string) => void;
}

export default function UploadZone({ file, previewUrl, disabled, onFile, onInvalid }: Props) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [dragOver, setDragOver] = useState(false);

  const handleFiles = (files: FileList | null) => {
    if (!files || files.length === 0) return;
    if (files.length > 1) {
      onInvalid('Please drop only one image at a time.');
      return;
    }
    const f = files[0]!;
    const problem = validateFile(f);
    if (problem) onInvalid(problem);
    else onFile(f);
  };

  const openPicker = () => {
    if (!disabled) inputRef.current?.click();
  };

  const onDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setDragOver(false);
    if (!disabled) handleFiles(e.dataTransfer.files);
  };

  const onKeyDown = (e: KeyboardEvent<HTMLDivElement>) => {
    if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault();
      openPicker();
    }
  };

  return (
    <div className="upload">
      <div
        className={`dropzone${dragOver ? ' drag-over' : ''}${previewUrl ? ' has-preview' : ''}${disabled ? ' disabled' : ''}`}
        role="button"
        tabIndex={0}
        aria-label="Choose or drag a leaf photo"
        onClick={openPicker}
        onKeyDown={onKeyDown}
        onDragEnter={(e) => {
          e.preventDefault();
          setDragOver(true);
        }}
        onDragOver={(e) => {
          e.preventDefault();
          e.dataTransfer.dropEffect = 'copy';
        }}
        onDragLeave={(e) => {
          if (!e.currentTarget.contains(e.relatedTarget as Node | null)) setDragOver(false);
        }}
        onDrop={onDrop}
      >
        {previewUrl ? (
          <img className="preview" src={previewUrl} alt="Preview of the selected image" />
        ) : (
          <div className="dropzone-empty">
            <div className="dropzone-icon" aria-hidden>
              ⬆
            </div>
            <p>
              <strong>Drag and drop a photo here</strong>
              <br />
              or click to choose a file
            </p>
          </div>
        )}
        {dragOver && <div className="drop-overlay">Drop to analyze</div>}
      </div>

      <div className="upload-actions">
        <button type="button" className="btn primary" onClick={openPicker} disabled={disabled}>
          {file ? 'Choose another photo' : 'Choose photo'}
        </button>
        <span className="hint">
          {file ? (
            <>
              <span className="file-name" title={file.name}>
                {file.name}
              </span>{' '}
              · {(file.size / 1024).toFixed(0)} KB
            </>
          ) : (
            'JPG, PNG or WEBP, max. 10 MB'
          )}
        </span>
      </div>

      <input
        ref={inputRef}
        type="file"
        accept={ACCEPT_ATTR}
        hidden
        onChange={(e) => {
          handleFiles(e.target.files);
          e.target.value = ''; // allows choosing the same file again
        }}
      />
    </div>
  );
}
