import React from 'react';
import ReactDOM from 'react-dom/client';
import '@fontsource-variable/manrope';
import '@fontsource-variable/newsreader';
import App from './App';
import { Analytics } from '@vercel/analytics/react';
import './styles.css';
import './editorial.css';

ReactDOM.createRoot(document.getElementById('root')!).render(<React.StrictMode><App /><Analytics mode={import.meta.env.PROD ? 'production' : 'development'} beforeSend={(event) => {
  try {
    const url = new URL(event.url, window.location.origin);
    url.search = '';
    url.hash = '';
    return { ...event, url: url.toString() };
  } catch {
    return null;
  }
}} /></React.StrictMode>);
