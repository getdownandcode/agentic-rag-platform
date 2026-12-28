import { useEffect, useRef, useState } from 'react';
import { RESIZE_KEYBOARD_STEP, clampPaneWidth } from '../lib/layout.js';

export function ResizeHandle({
  side,
  label,
  value,
  min,
  max,
  defaultValue,
  onChange,
}) {
  const [isDragging, setIsDragging] = useState(false);
  const dragStateRef = useRef(null);

  useEffect(() => {
    if (!isDragging) {
      return undefined;
    }

    document.body.classList.add('is-resizing-pane');

    const handlePointerMove = (event) => {
      const state = dragStateRef.current;
      if (!state) return;
      const delta = event.clientX - state.startX;
      const rawNext = side === 'left' ? state.startWidth + delta : state.startWidth - delta;
      onChange(clampPaneWidth(rawNext, min, max, defaultValue));
    };

    const handlePointerEnd = () => {
      dragStateRef.current = null;
      setIsDragging(false);
    };

    window.addEventListener('pointermove', handlePointerMove);
    window.addEventListener('pointerup', handlePointerEnd);
    window.addEventListener('pointercancel', handlePointerEnd);

    return () => {
      document.body.classList.remove('is-resizing-pane');
      window.removeEventListener('pointermove', handlePointerMove);
      window.removeEventListener('pointerup', handlePointerEnd);
      window.removeEventListener('pointercancel', handlePointerEnd);
    };
  }, [isDragging, side, min, max, defaultValue, onChange]);

  const handlePointerDown = (event) => {
    if (event.button !== 0) {
      return;
    }
    event.preventDefault();
    dragStateRef.current = {
      startX: event.clientX,
      startWidth: value,
    };
    setIsDragging(true);
  };

  const handleKeyDown = (event) => {
    if (event.key === 'ArrowLeft') {
      event.preventDefault();
      const delta = side === 'left' ? -RESIZE_KEYBOARD_STEP : RESIZE_KEYBOARD_STEP;
      onChange(clampPaneWidth(value + delta, min, max, defaultValue));
    } else if (event.key === 'ArrowRight') {
      event.preventDefault();
      const delta = side === 'left' ? RESIZE_KEYBOARD_STEP : -RESIZE_KEYBOARD_STEP;
      onChange(clampPaneWidth(value + delta, min, max, defaultValue));
    } else if (event.key === 'Home') {
      event.preventDefault();
      onChange(min);
    } else if (event.key === 'End') {
      event.preventDefault();
      onChange(max);
    }
  };

  const handleDoubleClick = () => {
    onChange(defaultValue);
  };

  return (
    <div
      role="separator"
      aria-orientation="vertical"
      aria-label={label}
      aria-valuemin={min}
      aria-valuemax={max}
      aria-valuenow={value}
      tabIndex={0}
      title="Drag to resize · Double-click to reset"
      className={[
        'resize-handle',
        side === 'left' ? 'resize-handle-right-edge' : 'resize-handle-left-edge',
        isDragging ? 'is-dragging' : '',
      ]
        .filter(Boolean)
        .join(' ')}
      onPointerDown={handlePointerDown}
      onKeyDown={handleKeyDown}
      onDoubleClick={handleDoubleClick}
    >
      <span className="resize-handle-bar" aria-hidden="true" />
    </div>
  );
}
