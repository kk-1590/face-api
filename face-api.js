async loadFaceApiModels() {
    await faceapi.nets.ssdMobilenetv1.loadFromUri('../assets/models');
    await faceapi.nets.tinyFaceDetector.loadFromUri('../assets/models');
    await faceapi.nets.faceLandmark68Net.loadFromUri('../assets/models');
    await faceapi.nets.faceRecognitionNet.loadFromUri('../assets/models');
  }


  async retryAsyncOperation<T>(operation: () => Promise<T>, retries: number = 3, delayMs: number = 2000): Promise<T | null> {
    for (let attempt = 1; attempt <= retries; attempt++) {
      try {
        console.log(`Attempt ${attempt}`);
        const result = await operation();
        if (result) return result;
      } catch (error) {
        console.error(`Error on attempt ${attempt}:`, error);
      }
      await new Promise((resolve) => setTimeout(resolve, delayMs));
    }
    return null;
  }


  async getDescriptorFromImage(
    imageDataUrl: string
  ): Promise<Float32Array | undefined> {
    try {
      const img = await this.retryFetchImage(imageDataUrl);
      if (!img) {
        console.error("Failed to fetch image after multiple attempts.");
        return undefined;
      }
      // Try detecting a face with different models (TinyFaceDetector and SSDMobilenetv1)
      let detection = await faceapi
        .detectSingleFace(
          img,
          new faceapi.TinyFaceDetectorOptions({
            inputSize: 160,
            scoreThreshold: 0.2,
          })
        )
        .withFaceLandmarks()
        .withFaceDescriptor();
      if (!detection) {
        detection = await faceapi
          .detectSingleFace(
            img,
            new faceapi.SsdMobilenetv1Options({ minConfidence: 0.2 })
          )
          .withFaceLandmarks()
          .withFaceDescriptor();
        if (!detection) {
          return undefined;
        }
      }
      return detection.descriptor;
    } catch (error) {
      return undefined;
    }
  }




async startFaceMatching() {
    const labeledFaceDescriptors: faceapi.LabeledFaceDescriptors[] = [];
    try {
      const descriptor = await this.retryAsyncOperation(() => this.getDescriptorFromImage(this.getFaceImages), 3, 2000);
      if (descriptor) {
        labeledFaceDescriptors.push(
          new faceapi.LabeledFaceDescriptors('registered', [descriptor])
        );
      } else {
        // this.openCustoALertForMsg(`The attendance image is invalid. <br> Please contact <b class='text-danger'>${this.proctorNumber ? this.proctorNumber : "Proctor ( 9045954396 )"}</b> for assistance.`);
        // this.warningExceedReturnToDashboard = true;
        console.error('No valid descriptor found for an image.');
      }
    } catch (error) {
      // this.openCustoALertForMsg(`The attendance image is invalid. <br> Please contact <b class='text-danger'>${this.proctorNumber ? this.proctorNumber : "Proctor ( 9045954396 )"}</b> for assistance.`);
      // this.warningExceedReturnToDashboard = true;
      console.error('Error fetching or processing image from URL:', error);
      return;
    }

    if (labeledFaceDescriptors.length === 0) {
      console.error(
        'No valid face descriptors found. Unable to initialize FaceMatcher.'
      );
      return;
    }

    const faceMatcher = new faceapi.FaceMatcher(labeledFaceDescriptors, 0.4);
    let unmatchedStartTime: number | null = null; // Time when unmatched face starts
    const unmatchedDuration = 2000; // 1 minute (in milliseconds)

    let noFaceStartTime: number | null = null; // Time when no face is detected
    const noFaceDuration = 2000; // 1 minute (in milliseconds) for no face detection

    let multipleFaceStartTime: number | null = null;
    const multipleFaceDuration = 1000;

    let lastCaptureTime: number | null = null; // Track last capture time
    const captureCooldown = 10000; // 10 seconds cooldown in milliseconds

    let personNotMatchedTime: number | null = null; // Track last capture time
    let personNotMatchedTimeCoolDown = this.personNotMatchedTimeCoolDownExtend; // 10 seconds cooldown in milliseconds

    let faceShowAlertTime: number | null = null; // Track last capture time
    let faceshowAlertDuration = this.faceshowAlertDurationExtend; // 10 seconds cooldown in milliseconds

    let matchSuccessStartTime: number | null = null; // Time when all checks pass
    const matchSuccessDuration = 3600000; // 10 minutes (300000 ms)

    let firstTimeSkip = 0;

    const detectFaces = async () => {
      const detections = await faceapi
        .detectAllFaces(
          this.directWebcam.nativeElement,
          new faceapi.TinyFaceDetectorOptions({
            inputSize: 416,
            scoreThreshold: 0.2,
          })
        )
        .withFaceLandmarks()
        .withFaceDescriptors();

      // Clear the previous canvas and draw the detections
      this.canvas
        .getContext('2d')
        .clearRect(0, 0, this.canvas.width, this.canvas.height);
      faceapi.matchDimensions(this.canvas, this.displaySize);

      const resizedDetections = faceapi.resizeResults(
        detections,
        this.displaySize
      );
      faceapi.draw.drawDetections(this.canvas, resizedDetections); // Draw the face box
      faceapi.draw.drawFaceLandmarks(this.canvas, resizedDetections);
      if (detections.length > 0) {
        const ctx = this.canvas.getContext('2d');
        if (!ctx) return;

        ctx.clearRect(0, 0, this.canvas.width, this.canvas.height); // Clear previous drawings

        detections.forEach(detection => {
          const resizedDetections = faceapi.resizeResults(detection, this.displaySize);
          const landmarks = resizedDetections.landmarks;

          // Face outline (including forehead extension)
          const faceOutline = landmarks.getJawOutline();
          const extendedOutline = [...faceOutline]; // Copy original outline

          // Add fake forehead points by estimating above the face outline
          const foreheadPoints = faceOutline.slice(0, 5).map(point =>
            new faceapi.Point(point.x, point.y - 50) // Create valid Point objects
          );
          extendedOutline.unshift(...foreheadPoints); // Add to the start of the outline

          // Draw filled face (including forehead)
          ctx.beginPath();
          ctx.moveTo(extendedOutline[0].x, extendedOutline[0].y);
          extendedOutline.forEach((point: faceapi.Point) => ctx.lineTo(point.x, point.y));
          ctx.closePath();
          ctx.fillStyle = 'rgba(255, 224, 189, 0.8)'; // Skin tone color
          ctx.fill();

          // Draw eyes with pupils
          const drawEye = (eye: faceapi.Point[], pupilColor: string) => {
            ctx.beginPath();
            eye.forEach((point: faceapi.Point, i: number) => {
              if (i === 0) ctx.moveTo(point.x, point.y);
              else ctx.lineTo(point.x, point.y);
            });
            ctx.closePath();
            ctx.fillStyle = 'white'; // Eye white color
            ctx.fill();

            // Calculate pupil center (approximation)
            const centerX = (eye[0].x + eye[3].x) / 2;
            const centerY = (eye[1].y + eye[5].y) / 2;

            // Draw pupil
            ctx.beginPath();
            ctx.arc(centerX, centerY, 5, 0, 2 * Math.PI); // Pupil size and position
            ctx.fillStyle = pupilColor; // Pupil color
            ctx.fill();
          };

          // Draw left eye with pupil
          const leftEye = landmarks.getLeftEye();
          drawEye(leftEye, 'black');

          // Draw right eye with pupil
          const rightEye = landmarks.getRightEye();
          drawEye(rightEye, 'black');

          // Draw mouth
          const mouth = landmarks.getMouth();
          ctx.beginPath();
          mouth.forEach((point: faceapi.Point, i: number) => {
            if (i === 0) ctx.moveTo(point.x, point.y);
            else ctx.lineTo(point.x, point.y);
          });
          ctx.closePath();
          ctx.fillStyle = 'rgba(255, 0, 0, 0.6)'; // Lip color
          ctx.fill();
        });
      }
      // Ensure displaySize is initialized
      if (
        !this.displaySize ||
        !this.displaySize.width ||
        !this.displaySize.height
      ) {
        console.error('Display size is not initialized correctly.');
        return;
      }

      // Resize results only if detections are found
      if (detections.length > 0) {
        noFaceStartTime = null;
        // const minMultipleFaceSize = 120; // Larger than regular face size filter

        // const validDetections = detections.filter(d => 
        //   d.detection.box.width > minMultipleFaceSize &&
        //   d.detection.box.height > minMultipleFaceSize &&
        //   d.detection.score > 0.6 // Apply a stricter confidence threshold only for multiple face detection
        // );
        if (detections.length > 1 && this.allowedMultiplePerson && !this.isSubjectiveQuestion) {
          if (multipleFaceStartTime === null) {
            multipleFaceStartTime = Date.now();
          }

          this.draggableError = 'Multiple Persons!';
          const elapsedTime = Date.now() - multipleFaceStartTime;

          if (elapsedTime >= multipleFaceDuration) {
            const currentMultipleTime = Date.now();
            if (!lastCaptureTime || currentMultipleTime - lastCaptureTime >= captureCooldown) {
              this.quizExamService
                .warningKeyPressed(
                  this.paperDetails[0].TransactionID,
                  'Multiple Face Detected!',
                  'Multiple Face',
                  this.countWarning,
                  this.paperDetails[0].TransactionID
                )
                .subscribe({
                  next: async (response: any) => {
                    if (response.status == 200) {
                      multipleFaceStartTime = null;
                      if (response.body.Update == 1) {
                        if (response.body && response.body.Msg.startsWith('Sorry')) {
                          this.openCustoALertForMsg(response.body.Msg);
                          this.warningExceedReturnToDashboard = true;
                          return;
                        } else {
                          this.countWarning++;
                          await this.updateProgressBar();
                        }
                      }
                    }

                    else {
                      if (response.method.toLowerCase() != 'options')
                        this.openCustoALertForMsg('Something went wrong / Please check your Internet Connection');
                    }
                  },
                  error: (response: any) => {
                    if (response.status == 401) {
                      this.openCustoALertForMsg('You are not authorized ! Please contact to administrator!');
                      this.authService.signOut();
                      location.replace('/home');
                    }
                    // else{
                    //   this.openCustoALertForMsg('Something went wrong / Please check your Internet Connection');
                    // }
                    console.log('Error in checkAttendance Component');
                  },
                });
              this.openCustoALertForMsg(
                'Multiple Persons Detected! Please make sure that such suspicious activities could result in your exam being terminated '
              );
              this.captureImage('Multiple Face');  // Only call if 10 seconds have passed since the last call
              lastCaptureTime = currentMultipleTime;  // Update the last capture time
            }
            multipleFaceStartTime = null; // Reset timer after alert
          }
          matchSuccessStartTime = null;
        } else {
          // this.multifaceCount =false;
          multipleFaceStartTime = null;
        }

        const currentFaceDescriptor = detections[0].descriptor;
        const bestMatch = faceMatcher.findBestMatch(currentFaceDescriptor);

        if (bestMatch.label === 'unknown' && !this.isSubjectiveQuestion) {
          // If unmatchedStartTime is null, set it to the current time
          if (unmatchedStartTime === null) {
            unmatchedStartTime = Date.now();
          }
          // Check if the face has been unmatched for 1 minute
          const elapsedTime = Date.now() - unmatchedStartTime;
          if (elapsedTime >= unmatchedDuration) {
            this.draggableError = 'Person is not matched';
            const currentNotMatchedTime = Date.now();


            if (!personNotMatchedTime || currentNotMatchedTime - personNotMatchedTime >= this.personNotMatchedTimeCoolDownExtend) {
              firstTimeSkip++;
              if (firstTimeSkip > 1) {
                this.openCustoALertForMsg(
                  'Person is not matched with the verified image! Please make sure that such suspicious activities could result in your exam being terminated'
                );
                firstTimeSkip = 0;
                this.captureImage('Face not matched');
                this.quizExamService
                  .warningKeyPressed(
                    this.paperDetails[0].TransactionID,
                    'Face does not matched!',
                    'Face not matched',
                    this.countWarning,
                    this.paperDetails[0].TransactionID
                  )
                  .subscribe({
                    next: async (response: any) => {
                      if (response.status == 200) {
                        if (response.body.Update == 1) {
                          if (response.body && response.body.Msg.startsWith('Sorry')) {
                            this.openCustoALertForMsg(response.body.Msg);
                            this.warningExceedReturnToDashboard = true;
                            return;
                          } else {
                            this.countWarning++;
                            await this.updateProgressBar();
                          }
                        }
                      }

                      else {
                        if (response.method.toLowerCase() != 'options')
                          this.openCustoALertForMsg('Something went wrong / Please check your Internet Connection');
                      }
                    },
                    error: (response: any) => {
                      if (response.status == 401) {
                        this.openCustoALertForMsg('You are not authorized ! Please contact to administrator!');
                        this.authService.signOut();
                        location.replace('/home');
                      }
                      // else{
                      //   this.openCustoALertForMsg('Something went wrong / Please check your Internet Connection');
                      // }
                      console.log('Error in checkAttendance Component');
                    },
                  });
              }
              noFaceStartTime = null; // Reset timer after alert 
              personNotMatchedTime = currentNotMatchedTime;
            }
            unmatchedStartTime = null; // Reset timer after alert
          }
          matchSuccessStartTime = null;
        } else {
          firstTimeSkip = 0;
          this.draggableError = 'Draggable';
          unmatchedStartTime = null; // Reset unmatched timer if face matches
          // If all checks pass, start the success timer
          if (matchSuccessStartTime === null) {
            matchSuccessStartTime = Date.now();
          }

          // Check if 5 minutes have passed without failure
          const successElapsedTime = Date.now() - matchSuccessStartTime;
          if (successElapsedTime >= matchSuccessDuration) {
            this.quizExamService
              .warningKeyPressed(
                this.paperDetails[0].TransactionID,
                'Person looks like an Image!',
                'Person Image',
                this.countWarning,
                this.paperDetails[0].TransactionID
              )
              .subscribe({
                next: async (response: any) => {
                  if (response.status == 200) {
                    multipleFaceStartTime = null;
                    if (response.body.Update == 1) {
                      if (response.body && response.body.Msg.startsWith('Sorry')) {
                        this.openCustoALertForMsg(response.body.Msg);
                        this.warningExceedReturnToDashboard = true;
                        return;
                      } else {
                        this.countWarning++;
                        await this.updateProgressBar();
                      }
                    }
                  }

                  else {
                    if (response.method.toLowerCase() != 'options')
                      this.openCustoALertForMsg('Something went wrong / Please check your Internet Connection');
                  }
                },
                error: (response: any) => {
                  if (response.status == 401) {
                    this.openCustoALertForMsg('You are not authorized ! Please contact to administrator!');
                    this.authService.signOut();
                    location.replace('/home');
                  }
                  // else{
                  //   this.openCustoALertForMsg('Something went wrong / Please check your Internet Connection');
                  // }
                  console.log('Error in checkAttendance Component');
                },
              });
            this.draggableError = 'Invalid User!';
            this.captureImage('Person Image');
            this.openCustoALertForMsg('Invalid User Detected! It seems you are not an authentic user. Please make sure that such suspicious activities could result in your exam being terminated');
            matchSuccessStartTime = null; // Reset success timer after logging
          }
        }
      } else {
        if (noFaceStartTime === null) {
          noFaceStartTime = Date.now(); // Start tracking time when no faces are detected
        }

        // Check if no faces have been detected for 1 minute
        const elapsedTime = Date.now() - noFaceStartTime;
        if (elapsedTime >= noFaceDuration && !this.isSubjectiveQuestion) {
          this.draggableError = 'No Person detected';
          const currentNoPersonTime = Date.now();
          const currentshowAlertNoPerson = Date.now();

          if (!faceShowAlertTime || currentshowAlertNoPerson - faceShowAlertTime >= this.faceshowAlertDurationExtend) {
            firstTimeSkip++;
            if (firstTimeSkip > 1) {
              firstTimeSkip = 0;
              this.openCustoALertForMsg(
                "We haven't detected anyone for a while! Please make sure that such suspicious activities could result in your exam being terminated"
              );
              this.captureImage('No Face');

              this.quizExamService
                .warningKeyPressed(
                  this.paperDetails[0].TransactionID,
                  'No Face detected !',
                  'No Face',
                  this.countWarning,
                  this.paperDetails[0].TransactionID
                )
                .subscribe({
                  next: async (response: any) => {
                    if (response.status == 200) {
                      if (response.body.Update == 1) {
                        if (response.body && response.body.Msg.startsWith('Sorry')) {
                          this.openCustoALertForMsg(response.body.Msg);
                          this.warningExceedReturnToDashboard = true;
                          return;
                        } else {
                          this.countWarning++;
                          await this.updateProgressBar();
                        }
                      }
                    }

                    else {
                      if (response.method.toLowerCase() != 'options')
                        this.openCustoALertForMsg('Something went wrong / Please check your Internet Connection');
                    }
                  },
                  error: (response: any) => {
                    if (response.status == 401) {
                      this.openCustoALertForMsg('You are not authorized ! Please contact to administrator!');
                      this.authService.signOut();
                      location.replace('/home');
                    }
                    // else{
                    //   this.openCustoALertForMsg('Something went wrong / Please check your Internet Connection');
                    // }
                    console.log('Error in checkAttendance Component');
                  },
                });

              lastCaptureTime = currentNoPersonTime;
            }
            const currentshowAlertNoPerson = Date.now();

            if (
              !faceShowAlertTime ||
              currentshowAlertNoPerson - faceShowAlertTime >=
              this.faceshowAlertDurationExtend
            ) {
              firstTimeSkip++;
              faceShowAlertTime = currentshowAlertNoPerson;
            }
            noFaceStartTime = null; // Reset timer after alert
          }
          matchSuccessStartTime = null;
        }
      }

      requestAnimationFrame(detectFaces);
    };
    // this.timeStart=false;
    detectFaces(); // Start the detection loop
  }
