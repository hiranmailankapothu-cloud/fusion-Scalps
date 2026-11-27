# Fusion Scalp Frontend

## Stack
- React 19 + Vite
- React Router
- Axios
- Tailwind CSS 4
- Lucide React icons

## Run locally

1. Open this `frontend` folder in a terminal.
2. Install dependencies:

   ```bash
   npm install
   ```

3. Start the FastAPI backend on `http://127.0.0.1:8000`.
4. Start Vite:

   ```bash
   npm run dev
   ```

Vite proxies `/api` requests to `http://127.0.0.1:8000` through `vite.config.js`.

## Role-based screens

- Patient: personal dashboard, upload/analysis, results, history, report, privacy and sharing settings, access history, doctor notes.
- Doctor: patient list based on patient consent, shared records, predictions and notes.
- Admin: dashboard statistics, pending doctor verification, recent activity and admin audit log.

## Registration and access

- Patient registration: `/signup`
- Doctor registration: `/doctor-signup` (account remains pending until admin approval)
- Admin: sign in with the administrator account provisioned in the backend.

The frontend stores the access token and user profile in browser local storage. The backend remains responsible for authorization and consent checks; hiding a page in the frontend is not a security boundary.

## Notes

- Do not put API secrets in frontend environment variables or source code.
- `Report.jsx` currently uses the browser print dialog to save a PDF.
- Doctor screens can show only the records returned by the consent-protected doctor APIs. The current backend does not yet provide doctor image/Grad-CAM streaming endpoints.
