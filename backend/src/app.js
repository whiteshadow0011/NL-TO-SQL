import express from "express";
import cors from "cors";
import helmet from "helmet";

import queryRoutes from "./routes/query.routes.js";
import errorMiddleware from "./middleware/error.middleware.js";

const app = express();

// Security middleware
app.use(helmet());

// CORS configuration
app.use(cors({
    origin: "http://localhost:5173",
    methods: ["GET", "POST"],
}));

// Parse JSON request bodies
app.use(express.json({ limit: "1mb" }));

// API routes
app.use("/api/query", queryRoutes);

// Health check
app.get("/api/health", (req, res) => {
    res.status(200).json({
        success: true,
        message: "NL-to-SQL backend is running",
        timestamp: new Date().toISOString(),
    });
});

// Handle unknown routes
app.use((req, res) => {
    res.status(404).json({
        success: false,
        message: "Route not found",
    });
});

// Centralized error handling
app.use(errorMiddleware);

export default app;
