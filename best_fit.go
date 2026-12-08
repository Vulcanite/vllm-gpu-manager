package main

import (
	"encoding/json"
	"io"
	"net/http"
	"vllm-manager/api"
)

var calculateBestFit = api.CalculateBestFit

func bestFitHandler(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		w.Header().Set("Allow", http.MethodPost)
		writeJSONError(w, http.StatusMethodNotAllowed, "method not allowed")
		return
	}
	r.Body = http.MaxBytesReader(w, r.Body, 16*1024)
	decoder := json.NewDecoder(r.Body)
	decoder.DisallowUnknownFields()
	var req api.BestFitRequest
	if err := decoder.Decode(&req); err != nil {
		writeJSONError(w, http.StatusBadRequest, "Invalid Best fit request: "+err.Error())
		return
	}
	if err := decoder.Decode(new(interface{})); err != io.EOF {
		writeJSONError(w, http.StatusBadRequest, "request must contain exactly one JSON object")
		return
	}
	result, err := calculateBestFit(getSettings().HFCache, req)
	if err != nil {
		writeAPIError(w, err)
		return
	}
	writeJSON(w, result)
}
