import dotenv from "dotenv";

dotenv.config();

const requiredVariables = ["DATABASE_URL"];

for (const variable of requiredVariables) {
    if (!process.env[variable]) {
        throw new Error(`Missing environment variable: ${variable}`);
    }
}

export const env = {
    port: Number(process.env.PORT) || 5000,
    nodeEnv: process.env.NODE_ENV || "development",
    databaseUrl: process.env.DATABASE_URL,
    pythonServiceUrl:
        process.env.PYTHON_SERVICE_URL || "http://127.0.0.1:8000",
};
