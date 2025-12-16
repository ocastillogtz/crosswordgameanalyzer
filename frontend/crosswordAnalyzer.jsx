import React, { useState } from 'react';
import 'bootstrap/dist/css/bootstrap.min.css';
import axios from 'axios';
import config from './config';


// ----- Send grid to backend for analysis -----
const handleAnalyze = async () => {
try {
const response = await axios.post(`${config.base_url}/analyze`, {
grid: board,
letters: letters
});
console.log(response.data);
} catch (err) {
console.error(err);
}
};


// ----- Cell update handler -----
const updateCell = (r, c, value) => {
const newBoard = { ...board };
newBoard[r][c].val = value;
setBoard(newBoard);
};


return (
<div className="container mt-4">
<h2 className="text-center mb-4">Crossword Game Analyzer</h2>


<div className="d-flex align-items-end mb-4">
<div className="me-3">
<label className="form-label fw-bold">
Upload a photo of the current boardgame status (only the american version is valid)
</label>
<input
type="file"
accept="image/png, image/jpeg"
className="form-control"
onChange={(e) => setFile(e.target.files[0])}
/>
</div>
<button className="btn btn-primary h-50 mb-1" onClick={handleSubmitImage}>Submit</button>
</div>


{/* 15x15 grid */}
<div className="mb-4">
{Array.from({ length: 15 }, (_, r) => (
<div key={r} className="d-flex">
{Array.from({ length: 15 }, (_, c) => (
<input
key={c}
maxLength={1}
value={board[r + 1][c + 1].val}
onChange={(e) => updateCell(r + 1, c + 1, e.target.value)}
style={{
width: "35px",
height: "35px",
textAlign: "center",
margin: "1px",
backgroundColor: board[r + 1][c + 1]["background-color"],
color: board[r + 1][c + 1]["font-color"],
fontWeight: board[r + 1][c + 1].bold ? "bold" : "normal",
}}
className="form-control p-0"
/>
))}
</div>
))}
</div>


{/* Playable letters input */}
<div className="mb-3">
<label className="form-label fw-bold">Current playable letters.</label>
<input
type="text"
className="form-control"
value={letters}
onChange={(e) => setLetters(e.target.value)}
maxLength={20}
/>
<div className="form-text">You can enter all the letters together without spaces.</div>
</div>


<button className="btn btn-success" onClick={handleAnalyze}>Analyze</button>
</div>
);
