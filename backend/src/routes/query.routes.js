import express from "express";

import { getSchema, generateSQL, executeQuery } from "../controller/query.controller.js";

const router = express.Router();

router.get("/schema", getSchema);

router.post("/generate", generateSQL);

router.post("/execute", executeQuery);

export default router;
