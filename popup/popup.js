document.addEventListener("DOMContentLoaded", () => {

    const fileInput = document.getElementById("fileInput");
    const resultDiv = document.getElementById("result");

    fileInput.addEventListener("change", async () => {

        const file = fileInput.files[0];
        if (!file) return;

        const reader = new FileReader();

        // reader.onload = function () {
        //     chrome.runtime.sendMessage(
        //         {
        //             type: "run-inference",
        //             imageBase64: reader.result
        //         },
        //         (response) => {
        //             resultDiv.textContent = "Result: " + response.text;
        //         }
        //     );
        // };
        reader.onload = function () {

    resultDiv.textContent = "Processing...";

    chrome.runtime.sendMessage(
        {
            type: "run-inference",
            imageBase64: reader.result
        },
        (response) => {

            if (chrome.runtime.lastError) {
                console.error(chrome.runtime.lastError);
                resultDiv.textContent = "Error occurred";
                return;
            }

            if (!response) {
                resultDiv.textContent = "No response";
                return;
            }

            resultDiv.textContent = "Result: " + response.text;
        }
    );
};

        reader.readAsDataURL(file);
    });

});