/*
Copyright 2026 The KServe Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

package llmisvc

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"time"
)

// runtimeLoRAAdapter identifies an immutable artifact without accepting a runtime filesystem path.
type runtimeLoRAAdapter struct {
	Name   string `json:"name"`
	URI    string `json:"uri"`
	Digest string `json:"digest"`
}

// runtimeLoRAIntentRequest fences a mutation to one service, pod and API process incarnation.
type runtimeLoRAIntentRequest struct {
	Owner       string               `json:"owner"`
	PodUID      string               `json:"podUID"`
	Epoch       string               `json:"epoch"`
	Namespace   string               `json:"namespace"`
	Sequence    int64                `json:"sequence"`
	DesiredHash string               `json:"desiredHash"`
	Adapters    []runtimeLoRAAdapter `json:"adapters"`
}

// runtimeLoRAState reports effects independently of the connection that requested them.
type runtimeLoRAState struct {
	ModelIDs     []string `json:"modelIDs"`
	Owner        string   `json:"owner"`
	PodUID       string   `json:"podUID"`
	Epoch        string   `json:"epoch"`
	Sequence     int64    `json:"sequence"`
	DesiredHash  string   `json:"desiredHash"`
	PreparedHash string   `json:"preparedHash"`
	ActiveHash   string   `json:"activeHash"`
	Healthy      bool     `json:"healthy"`
	Accepting    bool     `json:"accepting"`
	Busy         bool     `json:"busy"`
	Error        string   `json:"error"`
}

// runtimeLoRAHTTPClient implements the authenticated KServe endpoint-plugin protocol.
type runtimeLoRAHTTPClient struct {
	origin string
	token  string
	http   *http.Client
}

// newRuntimeLoRAHTTPClient creates a bounded client that never follows management redirects.
func newRuntimeLoRAHTTPClient(origin, token string, transport http.RoundTripper) (*runtimeLoRAHTTPClient, error) {
	parsed, err := url.Parse(origin)
	if err != nil || parsed.Host == "" || (parsed.Scheme != "http" && parsed.Scheme != "https") || parsed.User != nil || parsed.Path != "" || parsed.RawQuery != "" || parsed.Fragment != "" {
		return nil, errors.New("invalid runtime management origin")
	}

	if len(token) < 32 {
		return nil, errors.New("runtime management token is too short")
	}

	return &runtimeLoRAHTTPClient{
		origin: origin,
		token:  token,
		http: &http.Client{
			Timeout:   10 * time.Second,
			Transport: transport,
			CheckRedirect: func(*http.Request, []*http.Request) error {
				return http.ErrUseLastResponse
			},
		},
	}, nil
}

// State fetches bounded runtime observations without trusting a stale controller cache.
func (c *runtimeLoRAHTTPClient) State(ctx context.Context) (runtimeLoRAState, error) {
	var state runtimeLoRAState
	err := c.call(ctx, "state", nil, &state)

	if err == nil && (state.Epoch == "" || state.Owner == "" || state.PodUID == "") {
		err = errors.New("incomplete runtime identity")
	}

	return state, err
}

// Prepare starts a replayable staging operation.
func (c *runtimeLoRAHTTPClient) Prepare(ctx context.Context, intent runtimeLoRAIntentRequest) error {
	return c.call(ctx, "prepare", intent, nil)
}

// Activate starts a replayable publication and drain operation.
func (c *runtimeLoRAHTTPClient) Activate(ctx context.Context, intent runtimeLoRAIntentRequest) error {
	return c.call(ctx, "activate", intent, nil)
}

// call bounds request duration and response size and keeps response bodies out of errors.
func (c *runtimeLoRAHTTPClient) call(ctx context.Context, action string, input, output any) error {
	method := http.MethodGet
	var body io.Reader

	if input != nil {
		data, err := json.Marshal(input)
		if err != nil {
			return err
		}

		method = http.MethodPost
		body = bytes.NewReader(data)
	}

	request, err := http.NewRequestWithContext(ctx, method, c.origin+"/kserve/lora/"+action, body)
	if err != nil {
		return err
	}

	request.Header.Set("X-Kserve-Lora-Token", c.token)
	request.Header.Set("Content-Type", "application/json")
	response, err := c.http.Do(request)
	if err != nil {
		return fmt.Errorf("runtime %s request failed: %w", action, err)
	}
	defer response.Body.Close()

	if response.StatusCode < 200 || response.StatusCode >= 300 {
		return fmt.Errorf("runtime %s returned HTTP %d", action, response.StatusCode)
	}

	data, err := io.ReadAll(io.LimitReader(response.Body, (256<<10)+1))
	if err != nil {
		return err
	}

	if len(data) > 256<<10 {
		return errors.New("runtime response exceeds size limit")
	}

	if output != nil {
		return json.Unmarshal(data, output)
	}

	return nil
}
