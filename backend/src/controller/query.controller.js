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
                message: "Question is required"
            });
        }

        // 1. Get database schema
        const schema = await getDatabaseSchema();

        // 2. Generate initial SQL
        const response = await axios.post(
            `${process.env.PYTHON_SERVICE_URL}/generate-sql`,
            { question, schema }
        );

        const originalSQL = response.data.sql;
        console.log("Original SQL:", originalSQL);

        if (!originalSQL || typeof originalSQL !== "string") {
            throw new Error("Model did not return valid SQL");
        }

        // 3. Try validating and executing original SQL
        try {
            const result = await executeSQL(originalSQL);

            return res.status(200).json({
                success: true,
                question,
                sql: originalSQL,
                originalSQL,
                corrected: false,
                correctionAttempted: false,
                results: result.rows,
                rowCount: result.rowCount
            });

        } catch (initialError) {

            // Only attempt correction for SQL-related errors.
            const message = initialError.message || "";
            const isSQLStateError =
                typeof initialError.code === "string" &&
                (initialError.code.startsWith("42") ||
                 initialError.code.startsWith("22"));

            const isValidationError =
                /invalid SQL|only SELECT|table does not exist|column .* does not exist|unknown table|unknown table or alias|ambiguous|forbidden operation|multiple SQL statements|SELECT INTO|row-locking/i.test(message);

            if (!isSQLStateError && !isValidationError) {
                throw initialError;
            }

            console.log("Initial SQL failed:", message);
            console.log("Requesting SQL correction...");

            // 4. Ask the model to correct the SQL
            const correctionResponse = await axios.post(
                `${process.env.PYTHON_SERVICE_URL}/correct-sql`,
                {
                    question,
                    schema,
                    incorrect_sql: originalSQL,
                    error_message: message
                }
            );

            const correctedSQL = correctionResponse.data.sql;

            if (!correctedSQL || typeof correctedSQL !== "string") {
                throw new Error("Correction model did not return valid SQL");
            }

            console.log("Corrected SQL:", correctedSQL);

            // 5. Validate and execute corrected SQL once
            try {
                const result = await executeSQL(correctedSQL);

                return res.status(200).json({
                    success: true,
                    question,
                    originalSQL,
                    sql: correctedSQL,
                    corrected: true,
                    correctionAttempted: true,
                    results: result.rows,
                    rowCount: result.rowCount
                });

            } catch (correctionError) {

                return res.status(422).json({
                    success: false,
                    question,
                    originalSQL,
                    correctedSQL,
                    correctionAttempted: true,
                    message: "SQL correction failed validation or execution",
                    error: correctionError.message
                });
            }
        }

    } catch (error) {
        next(error);
    }
};
