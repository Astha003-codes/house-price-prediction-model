document.addEventListener("DOMContentLoaded", function () {
    // ---------------------------------
    // 1. State to City Dynamic Cascading
    // ---------------------------------
    const stateSelector = document.getElementById("state");
    const citySelector = document.getElementById("city");

    const stateCityMap = {
        "California": ["Los Angeles", "San Francisco", "San Diego"],
        "Texas": ["Houston", "Austin", "Dallas"],
        "New York": ["New York City", "Buffalo", "Rochester"]
    };

    function populateCities(selectedState) {
        citySelector.innerHTML = "";
        const cities = stateCityMap[selectedState] || [];
        cities.forEach(cityName => {
            const opt = document.createElement("option");
            opt.value = cityName;
            opt.textContent = cityName;
            citySelector.appendChild(opt);
        });
    }

    // Initialize cities dropdown based on default state value
    if (stateSelector && citySelector) {
        populateCities(stateSelector.value);
        stateSelector.addEventListener("change", function () {
            populateCities(this.value);
        });
    }

    // ---------------------------------
    // 2. Range Sliders Label Binding
    // ---------------------------------
    const rangeSliders = [
        { id: "area", displayId: "area-val", suffix: " sq ft" },
        { id: "lot_size", displayId: "lot-val", suffix: " sq ft" },
        { id: "garden_area", displayId: "garden-val", suffix: " sq ft" },
        { id: "distance", displayId: "distance-val", suffix: " miles" }
    ];

    rangeSliders.forEach(sliderConfig => {
        const sliderEl = document.getElementById(sliderConfig.id);
        const displayEl = document.getElementById(sliderConfig.displayId);
        if (sliderEl && displayEl) {
            sliderEl.addEventListener("input", function () {
                displayEl.textContent = this.value + sliderConfig.suffix;
            });
        }
    });

    // ---------------------------------
    // 3. API Valuation Prediction
    // ---------------------------------
    const valuationForm = document.getElementById("valuation-form");
    const submitBtn = document.getElementById("submit-btn");
    const btnLoader = document.getElementById("btn-loader");
    const btnText = submitBtn ? submitBtn.querySelector(".btn-text") : null;
    
    const resultContainer = document.getElementById("result-container");
    const predictedPriceDisplay = document.getElementById("predicted-price");
    const errorContainer = document.getElementById("error-container");
    const errorTextDisplay = document.getElementById("error-text");

    if (valuationForm) {
        valuationForm.addEventListener("submit", async function (e) {
            e.preventDefault();

            // Clear previous states
            if (resultContainer) resultContainer.classList.add("hidden");
            if (errorContainer) errorContainer.classList.add("hidden");

            // Show loading state
            if (btnLoader) btnLoader.style.display = "block";
            if (btnText) btnText.style.opacity = "0.6";
            if (submitBtn) submitBtn.disabled = true;

            const formData = new FormData(valuationForm);
            const payload = {};

            // 1. Gather text, numeric, and select outputs
            formData.forEach((value, key) => {
                payload[key] = value;
            });

            // 2. Handle checkboxes (convert booleans to 'Yes' / 'No' string flags)
            const checkboxes = valuationForm.querySelectorAll("input[type='checkbox']");
            checkboxes.forEach(box => {
                payload[box.name] = box.checked ? "Yes" : "No";
            });

            try {
                const response = await fetch("/predict", {
                    method: "POST",
                    headers: {
                        "Content-Type": "application/json"
                    },
                    body: JSON.stringify(payload)
                });

                const result = await response.json();

                // Restore button state
                if (btnLoader) btnLoader.style.display = "none";
                if (btnText) btnText.style.opacity = "1";
                if (submitBtn) submitBtn.disabled = false;

                if (response.ok && result.success) {
                    // Format price to currency: $X,XXX,XXX.XX
                    const formattedPrice = new Intl.NumberFormat('en-US', {
                        style: 'currency',
                        currency: 'USD',
                        minimumFractionDigits: 2
                    }).format(result.prediction);
                    
                    if (predictedPriceDisplay) {
                        predictedPriceDisplay.textContent = formattedPrice;
                    }
                    if (resultContainer) {
                        resultContainer.classList.remove("hidden");
                        // Smooth scroll to output
                        resultContainer.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
                    }
                } else {
                    if (errorTextDisplay) {
                        errorTextDisplay.textContent = result.error || "Failed to calculate valuation.";
                    }
                    if (errorContainer) {
                        errorContainer.classList.remove("hidden");
                    }
                }
            } catch (error) {
                // Restore button state
                if (btnLoader) btnLoader.style.display = "none";
                if (btnText) btnText.style.opacity = "1";
                if (submitBtn) submitBtn.disabled = false;

                if (errorTextDisplay) {
                    errorTextDisplay.textContent = "Unable to connect to Flask API server. Ensure backend is running.";
                }
                if (errorContainer) {
                    errorContainer.classList.remove("hidden");
                }
                console.error("Prediction AJAX request failure:", error);
            }
        });
    }
});