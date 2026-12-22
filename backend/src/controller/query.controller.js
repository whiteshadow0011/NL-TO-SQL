import axios from "axios";

import { getDatabaseSchema } from "../services/schema.service.js";
import { executeSQL } from "../services/query.service.js";


// Get database schema
export const getSchema = async (req, res, next) => {
    try {
        const schema = await getDatabaseSchema();

        res.status(200).json({
            success: true,
            schema,
        });
    } catch (error) {
        next(error);
    }
};


// Generate SQL using Python FastAPI
export const generateSQL = async (req, res, next) => {
    try {
        const { question } = req.body;

        if (typeof question !== "string" || !question.trim()) {
            return res.status(400).json({
                success: false,
                message: "Question is required",
            });
        }

        const schema = await getDatabaseSchema();

        const response = await axios.post(
            `${process.env.PYTHON_SERVICE_URL}/generate-sql`,
            {
                question,
                schema,
            }
        );

        res.status(200).json({
            success: true,
            question,
            sql: response.data.sql,
        });

    } catch (error) {
        next(error);
    }
};


// Generate and execute SQL in one request
export const executeQuery = async (req, res, next) => {
    try {
        const { question } = req.body;

        if (typeof question !== "string" || !question.trim()) {
            return res.status(400).json({
                success: false,
                message: "Question is required",
            });
        }

        // 1. Fetch database schema
        const schema = await getDatabaseSchema();

        // 2. Generate SQL using Python FastAPI
        const response = await axios.post(
            `${process.env.PYTHON_SERVICE_URL}/generate-sql`,
            {
                question,
                schema,
            }
        );

        const sql = response.data.sql;

        if (!sql || typeof sql !== "string") {
            throw new Error("Model did not return valid SQL");
        }

        // 3. Validate and execute generated SQL
        const result = await executeSQL(sql);

        // 4. Return SQL and database results
        res.status(200).json({
            success: true,
            question,
            sql,
            results: result.rows,
            rowCount: result.rowCount,
        });

    } catch (error) {
        console.log("err in executeQuery", error);
    }
};
