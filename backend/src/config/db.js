import pg from "pg";
import { env } from "./env.js";

const { Pool } = pg;

const pool = new Pool({
    connectionString: env.databaseUrl,
    max: 10,
    idleTimeoutMillis: 30000,
    connectionTimeoutMillis: 5000,
});

pool.on("connect", () => {
    console.log("PostgreSQL client connected");
});

pool.on("error", (error) => {
    console.error("Unexpected PostgreSQL pool error:", error);
});

export const connectDB = async () => {
    try {
        const client = await pool.connect();

        const result = await client.query("SELECT NOW()");

        console.log("PostgreSQL connected successfully");
        console.log("Database time:", result.rows[0].now);

        client.release();
    } catch (error) {
        console.error("PostgreSQL connection failed:", error.message);
        throw error;
    }
};

export default pool;
